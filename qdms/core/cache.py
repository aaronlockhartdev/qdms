"""DMS KV cache: paged block cache, combined cache layer, and HuggingFace wrapper."""

import gc
import math
from enum import Enum
from typing import Any

import torch
from transformers import CacheLayerMixin
from transformers.cache_utils import Cache


def _ceil_int_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _float_ceil(a: float) -> float:
    return math.ceil(a)


class Mode(Enum):
    """Cache operation modes."""

    START = 0
    PREFILL = 1
    INFERENCE = 2


class DMSPagedCacheLayer(CacheLayerMixin):
    """Paged block-based KV cache with DMS eviction support.

    Stores KV pairs in fixed-size blocks with a block table mapping sequence
    positions to blocks. Eviction is handled by marking the sliding window
    entry for the to-be-evicted position and overwriting it in-place.
    """

    def __init__(
        self,
        dms_window_size: int,
        max_context_length: int,
        block_size: int = 256,
        growth_factor: float = 1.5,
        accommodate_min_initial_context_length: int = 4096,
        disable_eviction: bool = False,
    ):
        super().__init__()
        assert block_size <= dms_window_size
        self.block_size = block_size
        self.dms_window_size = dms_window_size
        self.prefill_chunk_size = max(self.dms_window_size - 2, block_size)
        self.growth_factor = growth_factor
        self.min_initial_context_length = accommodate_min_initial_context_length
        self.disable_eviction = disable_eviction
        self.max_context_length = max_context_length
        self.max_blocks_per_sequence = _ceil_int_div(self.max_context_length, self.block_size)

        self.key_blocks: torch.Tensor | None = None
        self.value_blocks: torch.Tensor | None = None
        self.block_table: torch.Tensor | None = None
        self.free_page_ids: torch.Tensor | None = None
        self.cache_seq_lengths: torch.Tensor | None = None
        self.recent_info: torch.Tensor | None = None
        self.recent_info_position: torch.Tensor | None = None
        self.device: torch.device | None = None
        self.cumulative_length = 0
        self.prefill_mode = False

    def offload(self):
        if self.key_blocks is not None:
            self.key_blocks = self.key_blocks.to("cpu", non_blocking=True)
            self.value_blocks = self.value_blocks.to("cpu", non_blocking=True)
            self.block_table = self.block_table.to("cpu", non_blocking=True)
            self.free_page_ids = self.free_page_ids.to("cpu", non_blocking=True)
            self.cache_seq_lengths = self.cache_seq_lengths.to("cpu", non_blocking=True)
            if self.recent_info is not None:
                self.recent_info = self.recent_info.to("cpu", non_blocking=True)
                self.recent_info_position = self.recent_info_position.to("cpu", non_blocking=True)

    def enable_prefill_mode(self):
        self.prefill_mode = True
        self.disable_eviction = True
        self.recent_info = None
        self.recent_info_position = None

    def disable_prefill_mode(self, disable_eviction: bool):
        self.prefill_mode = False
        self.disable_eviction = disable_eviction
        if self.key_blocks is not None and self.recent_info is None and not disable_eviction:
            self._initialize_recent_info()

    def prefetch(self):
        if self.key_blocks is not None and self.key_blocks.device != self.device:
            self.key_blocks = self.key_blocks.to(self.device, non_blocking=True)
            self.value_blocks = self.value_blocks.to(self.device, non_blocking=True)
            self.block_table = self.block_table.to(self.device, non_blocking=True)
            self.free_page_ids = self.free_page_ids.to(self.device, non_blocking=True)
            self.cache_seq_lengths = self.cache_seq_lengths.to(self.device, non_blocking=True)
            if self.recent_info is not None:
                self.recent_info = self.recent_info.to(self.device, non_blocking=True)
                self.recent_info_position = self.recent_info_position.to(self.device, non_blocking=True)

    def reset(self):
        if self.key_blocks is not None:
            self.key_blocks = None
            self.value_blocks = None
            self.block_table = None
            self.free_page_ids = None
            self.cache_seq_lengths = None
            self.recent_info = None
            self.recent_info_position = None
            gc.collect()
            torch.cuda.empty_cache()
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor):
        raise NotImplementedError("Beam search not supported")

    def _get_free_pages(self, num_pages: int):
        assert self.free_page_ids is not None and self.key_blocks is not None

        while len(self.free_page_ids) < num_pages:

            def expand(t: torch.Tensor):
                return torch.cat(
                    [
                        t,
                        torch.zeros(
                            (
                                int(_float_ceil(t.size(0) * self.growth_factor) - t.size(0)),
                                *t.size()[1:],
                            ),
                            dtype=t.dtype,
                            device=t.device,
                        ),
                    ],
                    dim=0,
                )

            old_num = self.key_blocks.size(0)
            self.key_blocks = expand(self.key_blocks)
            self.value_blocks = expand(self.value_blocks)
            self.free_page_ids = torch.cat(
                [
                    self.free_page_ids,
                    torch.arange(old_num, self.key_blocks.size(0), dtype=torch.int32, device=self.device),
                ],
                dim=0,
            )

        result = self.free_page_ids[:num_pages]
        self.free_page_ids = self.free_page_ids[num_pages:]
        return result

    def _initialize_recent_info(self):
        assert self.cache_seq_lengths is not None
        self.recent_info = torch.zeros(
            (self.page_batch, self.dms_window_size, 2),
            dtype=torch.int32,
            device=self.device,
        )
        self.recent_info_position = self.cache_seq_lengths.clone()

    def lazy_initialization(self, key_states: torch.Tensor):
        self.dtype = key_states.dtype
        self.device = key_states.device
        self.batch_size, self.num_heads, _, self.head_dim = key_states.shape
        self.page_batch = self.batch_size * self.num_heads

        initial_num_blocks = max(
            _ceil_int_div(self.min_initial_context_length, self.block_size) * self.page_batch,
            self.page_batch,
        )

        self.block_table = -torch.ones(
            self.page_batch,
            self.max_blocks_per_sequence + 1,
            dtype=torch.int32,
            device=self.device,
        )
        self.key_blocks = torch.zeros(
            (initial_num_blocks, self.block_size, 1, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.value_blocks = torch.zeros(
            (initial_num_blocks, self.block_size, 1, self.head_dim),
            dtype=self.dtype,
            device=self.device,
        )
        self.free_page_ids = torch.arange(
            0, initial_num_blocks, dtype=torch.int32, device=self.device
        )
        self.cache_seq_lengths = torch.zeros(self.page_batch, dtype=torch.int32, device=self.device)

        if not self.disable_eviction:
            self._initialize_recent_info()

        self.block_table[:, 0] = self._get_free_pages(self.block_table.size(0))

    def _handle_page_allocation(self, requires_free_page: torch.Tensor, page_batch_index: torch.Tensor):
        if requires_free_page.any():
            req_free = page_batch_index[requires_free_page]
            free_pages = self._get_free_pages(len(req_free))
            self.block_table[
                req_free,
                self.cache_seq_lengths[req_free] // self.block_size,
            ] = free_pages

    def _update_single(self, key_states: torch.Tensor, value_states: torch.Tensor, eviction_info: torch.Tensor):
        batch_x_head, seq_len, _head_dim = key_states.size()
        page_batch_index = torch.arange(batch_x_head, dtype=torch.int32, device=self.device)
        assert seq_len == 1

        requires_free_page = _aux_paged_update_single(
            key_states=key_states,
            value_states=value_states,
            eviction_info=eviction_info,
            recent_info=self.recent_info,
            recent_info_position=self.recent_info_position,
            block_table=self.block_table,
            key_blocks=self.key_blocks,
            value_blocks=self.value_blocks,
            cache_seq_lengths=self.cache_seq_lengths,
            page_batch_index=page_batch_index,
            dms_window_size=self.dms_window_size,
            block_size=self.block_size,
            disable_eviction=self.disable_eviction,
        )

        self._handle_page_allocation(requires_free_page, page_batch_index)

    def _update_many(self, key_states, value_states, eviction_info, sequence_lengths):
        page_batch, seq_len, head_dim = key_states.size()
        assert page_batch == self.page_batch
        assert self.head_dim == head_dim

        is_non_empty = sequence_lengths > 0
        start_positions = seq_len - sequence_lengths
        end_positions = start_positions + sequence_lengths
        page_batch_index = torch.arange(page_batch, dtype=torch.int32, device=self.device)

        while (start_positions < end_positions).any():
            chunk_indexer = torch.arange(self.prefill_chunk_size, dtype=torch.int32, device=self.device)[None, :]

            update_mask = chunk_indexer < (self.block_size - (self.cache_seq_lengths[:, None] % self.block_size))
            chunk_indexer = start_positions[:, None] + chunk_indexer
            update_mask = torch.logical_and(update_mask, chunk_indexer < end_positions[:, None])
            chunk_indexer = torch.clamp(torch.minimum(chunk_indexer, end_positions[:, None] - 1), min=0)
            true_update_size = update_mask.to(torch.int32).sum(dim=1)
            chunk_indexer = torch.clamp(
                torch.minimum(chunk_indexer, start_positions[:, None] + true_update_size[:, None] - 1),
                min=0,
            )

            key_chunk = key_states[page_batch_index[:, None], chunk_indexer]
            value_chunk = value_states[page_batch_index[:, None], chunk_indexer]
            eviction_chunk = eviction_info[page_batch_index[:, None], chunk_indexer]

            requires_free_page = _aux_paged_update_many(
                key_chunk=key_chunk,
                value_chunk=value_chunk,
                eviction_info_chunk=eviction_chunk,
                block_table=self.block_table,
                key_blocks=self.key_blocks,
                value_blocks=self.value_blocks,
                cache_seq_lengths=self.cache_seq_lengths,
                recent_info=self.recent_info,
                recent_info_position=self.recent_info_position,
                page_batch_index=page_batch_index,
                update_mask=update_mask,
                true_update_size=true_update_size,
                is_non_empty=is_non_empty,
                dms_window_size=self.dms_window_size,
                block_size=self.block_size,
                disable_eviction=self.disable_eviction,
            )

            self._handle_page_allocation(requires_free_page, page_batch_index)
            start_positions[...] += true_update_size

    def fast_update_ignore_eviction(self, key_states: torch.Tensor, value_states: torch.Tensor, sequence_lengths: torch.Tensor):
        if self.key_blocks is None:
            self.lazy_initialization(key_states)

        assert self.disable_eviction, "fast_update_ignore_eviction requires disable_eviction=True"
        assert sequence_lengths.max().item() != 0

        batch, head, seq_len, head_dim = key_states.size()
        self.cumulative_length += seq_len

        key_states = key_states.reshape(self.page_batch, seq_len, head_dim)
        value_states = value_states.reshape(self.page_batch, seq_len, head_dim)
        sequence_lengths = sequence_lengths.reshape(self.page_batch)

        last_allocated = self.cache_seq_lengths // self.block_size
        last_required = (self.cache_seq_lengths + sequence_lengths) // self.block_size
        blocks_to_alloc = last_required - last_allocated
        max_blocks = blocks_to_alloc.max().item()

        if max_blocks > 0:
            total = blocks_to_alloc.sum()
            free_blocks = self._get_free_pages(total)
            free_block_indexer = blocks_to_alloc.cumsum(dim=0)
            free_block_write = torch.arange(max_blocks, device=self.device, dtype=torch.int32)
            free_block_write = last_allocated[:, None] + 1 + free_block_write[None, :]
            free_block_write = torch.minimum(
                free_block_write,
                last_allocated[:, None] + blocks_to_alloc[:, None] + 1,
            )
            free_block_offset = torch.nn.functional.pad(free_block_indexer, (1, -1), value=0)
            free_block_get = torch.arange(max_blocks, device=self.device, dtype=torch.int32)
            free_block_get = torch.minimum(free_block_get[None, :], blocks_to_alloc[:, None])
            free_block_get = free_block_offset[:, None] + free_block_get
            free_block_get = torch.clamp(free_block_get, max=total - 1)
            free_assignment = free_blocks[free_block_get]

            mask = (free_block_write <= last_required[:, None]).to(torch.int32)
            masked_assignment = free_assignment * mask - (1 - mask) * torch.ones_like(free_assignment)
            self.block_table.scatter_(dim=1, index=free_block_write, src=masked_assignment)

        write_seq_pos = torch.arange(seq_len, device=self.cache_seq_lengths.device, dtype=self.cache_seq_lengths.dtype)
        write_seq_pos = self.cache_seq_lengths[:, None] + write_seq_pos[None, :]
        write_seq_pos = torch.minimum(write_seq_pos, (self.cache_seq_lengths + sequence_lengths)[:, None])

        source_seq_pos = (seq_len - sequence_lengths)[:, None] + torch.arange(seq_len, device=self.device, dtype=torch.int32)[None, :]
        source_seq_pos = torch.clamp(source_seq_pos, max=seq_len - 1)

        write_block_ids = write_seq_pos // self.block_size
        write_block_offsets = write_seq_pos % self.block_size
        block_ids = self.block_table.gather(dim=1, index=write_block_ids)

        source_seq_pos = source_seq_pos[:, :, None].broadcast_to(self.page_batch, seq_len, head_dim)
        keys_to_write = key_states.gather(dim=1, index=source_seq_pos)
        self.key_blocks[block_ids, write_block_offsets, 0, :] = keys_to_write
        values_to_write = value_states.gather(dim=1, index=source_seq_pos)
        self.value_blocks[block_ids, write_block_offsets, 0, :] = values_to_write
        self.cache_seq_lengths += sequence_lengths

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs: dict[str, Any]):
        eviction_info = cache_kwargs["eviction_info"]
        sequence_lengths = cache_kwargs["sequence_lengths"]
        cumulative_length = cache_kwargs["cumulative_length"]

        if self.key_blocks is None:
            self.lazy_initialization(key_states)

        batch, head, seq_len, head_dim = key_states.size()
        key_states = key_states.reshape(self.page_batch, seq_len, head_dim)
        value_states = value_states.reshape(self.page_batch, seq_len, head_dim)
        eviction_info = eviction_info.reshape(self.page_batch, seq_len)
        if sequence_lengths is not None:
            sequence_lengths = sequence_lengths.reshape(self.page_batch)

        if seq_len == 1 and not self.prefill_mode:
            self._update_single(key_states, value_states, eviction_info)
        else:
            self._update_many(key_states, value_states, eviction_info, sequence_lengths)

        self.cumulative_length += cumulative_length

    def get_block_table(self):
        return self.block_table

    def get_key_blocks(self):
        return self.key_blocks

    def get_value_blocks(self):
        return self.value_blocks

    def get_seq_lengths(self):
        return self.cache_seq_lengths

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        kv_offset = 0
        query_length = cache_position.shape[0]
        past_seen = self.get_seq_length()
        return query_length + past_seen, kv_offset

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        return self.max_context_length


@torch.compile()
def _aux_paged_update_single(
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    eviction_info: torch.Tensor,
    recent_info: torch.Tensor | None,
    recent_info_position: torch.Tensor | None,
    block_table: torch.Tensor,
    key_blocks: torch.Tensor,
    value_blocks: torch.Tensor,
    cache_seq_lengths: torch.Tensor,
    page_batch_index: torch.Tensor,
    dms_window_size: int,
    block_size: int,
    disable_eviction: bool,
):
    page_batch = key_states.size(0)
    last_block_id = cache_seq_lengths // block_size
    next_pos_in_block = cache_seq_lengths % block_size

    if recent_info is not None:
        cand_pos = recent_info_position % recent_info.size(1)  # type: ignore
        cand_info = recent_info[page_batch_index, cand_pos]
        to_evict = cand_info[:, 1] == 1
        to_evict_kv = to_evict.to(key_blocks.dtype)
        to_evict_int = to_evict.to(torch.int32)
        evict_pos = cand_info[:, 0]
        evict_table_block = evict_pos // block_size
        evict_pos_in_block = evict_pos % block_size

        evict_key = key_states.squeeze(1)
        evict_val = value_states.squeeze(1)

        block_ids = block_table[page_batch_index, evict_table_block]
        key_blocks[block_ids, evict_pos_in_block, 0, :] = (
            key_blocks[block_ids, evict_pos_in_block, 0, :] * (1 - to_evict_kv[:, None])
            + evict_key * to_evict_kv[:, None]
        )
        value_blocks[block_ids, evict_pos_in_block, 0, :] = (
            value_blocks[block_ids, evict_pos_in_block, 0, :] * (1 - to_evict_kv[:, None])
            + evict_val * to_evict_kv[:, None]
        )

        block_ids = block_table[page_batch_index, last_block_id]
        value_blocks[block_ids, next_pos_in_block, 0, :] = (
            value_blocks[block_ids, next_pos_in_block, 0, :] * to_evict_kv[:, None]
            + evict_val * (1 - to_evict_kv[:, None])
        )
        key_blocks[block_ids, next_pos_in_block, 0, :] = (
            key_blocks[block_ids, next_pos_in_block, 0, :] * to_evict_kv[:, None]
            + evict_key * (1 - to_evict_kv[:, None])
        )

        final_pos = evict_pos * to_evict_int + (1 - to_evict_int) * cache_seq_lengths
        prev_pos = (recent_info_position + recent_info.size(1) - 1) % recent_info.size(1)  # type: ignore
        recent_info[page_batch_index, prev_pos, 1] = (
            eviction_info[:, 0] * (cache_seq_lengths > 0).to(torch.int32)
        ).to(torch.int32)
        recent_info[page_batch_index, cand_pos, 1] = 0
        recent_info[page_batch_index, cand_pos, 0] = final_pos
        recent_info_position[...] += 1
        cache_seq_lengths[...] = cache_seq_lengths + (1 - to_evict_int)
        requires_free = torch.logical_and((cache_seq_lengths % block_size) == 0, to_evict_int == 0)
    else:
        block_ids = block_table[page_batch_index, last_block_id]
        key_blocks[block_ids, next_pos_in_block, 0, :] = key_states.squeeze(1)
        value_blocks[block_ids, next_pos_in_block, 0, :] = value_states.squeeze(1)
        cache_seq_lengths[...] = cache_seq_lengths + 1
        requires_free = (cache_seq_lengths % block_size) == 0

    return requires_free


@torch.compile()
def _aux_paged_update_many(
    key_chunk: torch.Tensor,
    value_chunk: torch.Tensor,
    eviction_info_chunk: torch.Tensor,
    block_table: torch.Tensor,
    key_blocks: torch.Tensor,
    value_blocks: torch.Tensor,
    cache_seq_lengths: torch.Tensor,
    recent_info: torch.Tensor | None,
    recent_info_position: torch.Tensor | None,
    page_batch_index: torch.Tensor,
    update_mask: torch.Tensor,
    true_update_size: torch.Tensor,
    is_non_empty: torch.Tensor,
    dms_window_size: int,
    block_size: int,
    disable_eviction: bool,
):
    page_batch = key_chunk.size(0)
    chunk_len = key_chunk.size(1)
    head_dim = key_chunk.size(-1)

    device = key_chunk.device
    chunk_indexer = torch.arange(chunk_len, dtype=torch.int32, device=device)

    if recent_info is not None:
        update_evict_pos = (recent_info_position - 1) % recent_info.size(1)  # type: ignore
        update_evict_mask = (cache_seq_lengths > 0).to(torch.int32)
        recent_info[page_batch_index, update_evict_pos, 1] = (
            eviction_info_chunk[:, 0] * update_evict_mask
            + (1 - update_evict_mask) * recent_info[page_batch_index, update_evict_pos, 1]
        ).to(torch.int32)

        evic_pos_in_recent = (
            recent_info_position[:, None]  # type: ignore
            + torch.minimum(chunk_indexer[None, :], true_update_size[:, None] - 1)
        ) % recent_info.size(1)
        evic_pos_in_seq = recent_info[page_batch_index[:, None], evic_pos_in_recent, 0]
        confirmed_evict = (
            recent_info[page_batch_index[:, None], evic_pos_in_recent, 1] == 1
        )
        confirmed_evict = torch.logical_and(confirmed_evict, is_non_empty[:, None])
        confirmed_evict[:, 1:] = torch.logical_and(
            confirmed_evict[:, 1:],
            evic_pos_in_recent[:, 1:] != evic_pos_in_recent[:, :-1],
        )
        confirmed_cum = confirmed_evict.to(torch.int32).cumsum(dim=-1)
        confirmed_evict = torch.logical_and(confirmed_evict, confirmed_cum <= true_update_size[:, None])
        num_confirmed = confirmed_evict.to(torch.int32).sum(dim=-1)
        new_positions = true_update_size - num_confirmed

        new_free = cache_seq_lengths[:, None] + torch.clamp(
            torch.minimum(chunk_indexer[None, :], new_positions[:, None] - 1),
            min=0,
        )
        potential_positions = torch.cat([evic_pos_in_seq, new_free], dim=-1)

        confirmed_padding = torch.zeros_like(confirmed_evict)
        padding_chunk_size = chunk_len - num_confirmed[:, None]
        indexer = torch.minimum(
            chunk_indexer[None, :],
            torch.clamp(padding_chunk_size - 1, min=0),
        )
        confirmed_padding[page_batch_index[:, None], indexer] = True
        confirmed_padding = torch.logical_and(confirmed_padding, padding_chunk_size > 0)
        confirmed_evict = torch.cat([confirmed_evict, confirmed_padding], dim=-1)

        pad_selector = (new_positions > 0).to(torch.int32)[:, None]
        potential_positions[:, chunk_len:] = (
            pad_selector * potential_positions[:, chunk_len:]
            + (1 - pad_selector) * potential_positions[:, [chunk_len - 1]]
        )

        new_write_pos = potential_positions[confirmed_evict].reshape(page_batch, chunk_len)
        new_write_pos = new_write_pos * is_non_empty[:, None] + cache_seq_lengths[:, None] * (~is_non_empty[:, None])

        _write_kv_blocks(
            block_table=block_table,
            blocks=key_blocks,
            write_positions=new_write_pos,
            values=key_chunk,
            page_batch_index=page_batch_index,
        )
        _write_kv_blocks(
            block_table=block_table,
            blocks=value_blocks,
            write_positions=new_write_pos,
            values=value_chunk,
            page_batch_index=page_batch_index,
        )

        recent_idx = torch.minimum(chunk_indexer[None, :], torch.clamp(true_update_size[:, None] - 1, min=0))
        recent_info_idx = (recent_info_position[:, None] + recent_idx) % recent_info.size(1)  # type: ignore
        non_empty = (true_update_size[:, None] > 0).to(torch.int32)
        recent_info[page_batch_index[:, None], recent_info_idx, 0] = (
            new_write_pos * non_empty
            + recent_info[page_batch_index[:, None], recent_info_idx, 0] * (1 - non_empty)
        ).to(torch.int32)

        eviction_shifted = torch.cat([eviction_info_chunk[:, 1:], torch.zeros_like(eviction_info_chunk[:, [0]])], dim=-1)
        recent_info[page_batch_index[:, None], recent_info_idx, 1] = (
            eviction_shifted * non_empty
            + recent_info[page_batch_index[:, None], recent_info_idx, 1] * (1 - non_empty)
        ).to(torch.int32)

        recent_info_position[...] += true_update_size
        cache_seq_lengths[...] += new_positions
        require_free = torch.logical_and(new_positions > 0, cache_seq_lengths % block_size == 0)
    else:
        new_write_pos = cache_seq_lengths[:, None] + torch.clamp(
            torch.minimum(chunk_indexer[None, :], true_update_size[:, None] - 1), min=0
        )
        _write_kv_blocks(
            block_table=block_table,
            blocks=key_blocks,
            write_positions=new_write_pos,
            values=key_chunk,
            page_batch_index=page_batch_index,
        )
        _write_kv_blocks(
            block_table=block_table,
            blocks=value_blocks,
            write_positions=new_write_pos,
            values=value_chunk,
            page_batch_index=page_batch_index,
        )
        cache_seq_lengths[...] += true_update_size
        require_free = torch.logical_and(true_update_size > 0, cache_seq_lengths % block_size == 0)

    return require_free


def _write_kv_blocks(
    block_table: torch.Tensor,
    blocks: torch.Tensor,
    write_positions: torch.Tensor,
    values: torch.Tensor,
    page_batch_index: torch.Tensor,
):
    page_batch, chunk_len = write_positions.size()
    block_size = blocks.size(1)
    block_table_id = write_positions // block_size
    pos_in_block = write_positions % block_size
    block_id = block_table[page_batch_index[:, None], block_table_id]
    blocks[block_id, pos_in_block, 0, :] = values[:, :, None, :].squeeze(2)


class DMSContCacheLayer(CacheLayerMixin):
    """Contiguous (non-paged) KV cache layer used for prefill."""

    def __init__(
        self,
        dms_window_size: int,
        max_context_length: int,
        block_size: int = 256,
        growth_factor: float = 1.5,
        accommodate_min_initial_context_length: int = 4096,
        disable_eviction: bool = False,
    ):
        super().__init__()
        self.dms_window_size = dms_window_size
        self.max_context_length = max_context_length
        self.block_size = block_size
        self.growth_factor = growth_factor
        self.min_initial_context_length = accommodate_min_initial_context_length
        self.disable_eviction = disable_eviction
        self.key_cache: torch.Tensor | None = None
        self.value_cache: torch.Tensor | None = None
        self.eviction_info: torch.Tensor | None = None
        self.cache_seq_lengths: torch.Tensor | None = None
        self.cumulative_length = 0
        self.device = None

    def offload(self):
        if self.key_cache is not None:
            self.key_cache = self.key_cache.to("cpu", non_blocking=True)
            self.value_cache = self.value_cache.to("cpu", non_blocking=True)
            self.eviction_info = self.eviction_info.to("cpu", non_blocking=True)
            self.cache_seq_lengths = self.cache_seq_lengths.to("cpu", non_blocking=True)

    def prefetch(self):
        if self.key_cache is not None and self.key_cache.device != self.device:
            self.key_cache = self.key_cache.to(self.device, non_blocking=True)
            self.value_cache = self.value_cache.to(self.device, non_blocking=True)
            self.eviction_info = self.eviction_info.to(self.device, non_blocking=True)
            self.cache_seq_lengths = self.cache_seq_lengths.to(self.device, non_blocking=True)

    def reset(self):
        self.key_cache = None
        self.value_cache = None
        self.eviction_info = None
        self.cache_seq_lengths = None
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor):
        raise NotImplementedError("Beam search not supported")

    def lazy_initialization(self, key_states: torch.Tensor):
        return None

    def update(self):
        raise NotImplementedError("update not implemented for contiguous cache")

    def is_initialized(self) -> bool:
        return self.key_cache is not None

    def replace(self, key_states, value_states, cache_kwargs):
        if self.device is None:
            self.device = key_states.device
        self.cumulative_length = cache_kwargs["cumulative_length"]
        self.key_cache = key_states
        self.value_cache = value_states
        self.eviction_info = cache_kwargs["eviction_info"]
        self.cache_seq_lengths = cache_kwargs["sequence_lengths"]

    def get_cache(self):
        return self.key_cache, self.value_cache, self.cache_seq_lengths, self.eviction_info

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        kv_offset = 0
        query_length = cache_position.shape[0]
        past_seen = self.get_seq_length()
        return query_length + past_seen, kv_offset

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        return self.max_context_length


class DMSCombinedCacheLayer(CacheLayerMixin):
    """Combined contiguous + paged cache for prefill and inference.

    During prefill, both contiguous (recent tokens) and paged (older tokens)
    caches are populated. During inference, the contiguous cache is flushed
    into the paged cache and only the paged cache is used.
    """

    def __init__(
        self,
        dms_window_size: int,
        max_context_length: int,
        block_size: int = 256,
        growth_factor: float = 1.5,
        accommodate_min_initial_context_length: int = 4096,
        disable_eviction: bool = False,
    ):
        super().__init__()
        self.dms_window_size = dms_window_size
        self.block_size = block_size
        self.disable_eviction = disable_eviction
        self.paged_cache = DMSPagedCacheLayer(
            dms_window_size=dms_window_size,
            max_context_length=max_context_length,
            block_size=block_size,
            growth_factor=growth_factor,
            accommodate_min_initial_context_length=accommodate_min_initial_context_length,
            disable_eviction=True,
        )
        self.cont_cache = DMSContCacheLayer(
            dms_window_size=dms_window_size,
            max_context_length=max_context_length,
            block_size=block_size,
            growth_factor=growth_factor,
            accommodate_min_initial_context_length=accommodate_min_initial_context_length,
            disable_eviction=True,
        )
        self.max_context_length = max_context_length
        self.current_mode = Mode.START
        self.cumulative_length = 0

    def offload(self):
        self.paged_cache.offload()
        self.cont_cache.offload()

    def prefetch(self):
        self.paged_cache.prefetch()
        self.cont_cache.prefetch()

    def reset(self):
        self.paged_cache.reset()
        self.cont_cache.reset()
        self.current_mode = Mode.START
        self.cumulative_length = 0

    def reorder_cache(self, beam_idx: torch.LongTensor):
        raise NotImplementedError("Beam search not supported")

    def lazy_initialization(self, key_states):
        return None

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, cache_kwargs: dict[str, Any]):
        assert self.current_mode != Mode.START

        batch, head, seq_len, head_dim = key_states.size()
        seq_lengths = cache_kwargs["sequence_lengths"]
        eviction_info = cache_kwargs["eviction_info"]
        cumulative_length = cache_kwargs["cumulative_length"]
        self.cumulative_length += cumulative_length

        if self.current_mode == Mode.PREFILL:
            keys_recent = key_states[:, :, -self.cont_cache.dms_window_size:, :]
            keys_to_paged = key_states[:, :, : -self.cont_cache.dms_window_size, :]
            values_recent = value_states[:, :, -self.cont_cache.dms_window_size:, :]
            values_to_paged = value_states[:, :, : -self.cont_cache.dms_window_size, :]
            evict_recent = eviction_info[..., -self.cont_cache.dms_window_size:]
            seq_lengths_recent = torch.clamp(seq_lengths, max=self.cont_cache.dms_window_size)
            seq_lengths_paged = (seq_lengths - self.cont_cache.dms_window_size).clamp(min=0)

            cum_to_paged = keys_to_paged.shape[2]
            if cum_to_paged > 0 and seq_lengths_paged.max() > 0:
                self.paged_cache.fast_update_ignore_eviction(
                    key_states=keys_to_paged,
                    value_states=values_to_paged,
                    sequence_lengths=seq_lengths_paged,
                )

            self.cont_cache.replace(
                key_states=keys_recent,
                value_states=values_recent,
                cache_kwargs={
                    "eviction_info": evict_recent,
                    "sequence_lengths": seq_lengths_recent,
                    "cumulative_length": keys_recent.shape[2],
                },
            )
        elif self.current_mode == Mode.INFERENCE:
            assert seq_lengths is None
            assert cumulative_length == 1
            assert self.cont_cache.cumulative_length == 0
            self.paged_cache.update(
                key_states=key_states,
                value_states=value_states,
                cache_kwargs={
                    "eviction_info": eviction_info,
                    "sequence_lengths": None,
                    "cumulative_length": 1,
                },
            )

    def prefill_mode(self):
        if self.current_mode != Mode.PREFILL:
            self.paged_cache.enable_prefill_mode()
        self.current_mode = Mode.PREFILL

    def inference_mode(self):
        if self.current_mode == Mode.INFERENCE:
            pass
        elif self.current_mode == Mode.PREFILL:
            key_states, value_states, seq_lengths, eviction_info = self.cont_cache.get_cache()
            self.current_mode = Mode.INFERENCE
            self.paged_cache.disable_prefill_mode(disable_eviction=self.disable_eviction)
            self.paged_cache.update(
                key_states=key_states,
                value_states=value_states,
                cache_kwargs={
                    "eviction_info": eviction_info,
                    "sequence_lengths": seq_lengths,
                    "cumulative_length": self.cont_cache.cumulative_length,
                },
            )
            self.cont_cache.reset()
        elif self.current_mode == Mode.START:
            self.current_mode = Mode.INFERENCE

    def start_mode(self):
        assert self.current_mode == Mode.START

    def get_recent_cache(self):
        return self.cont_cache.get_cache()

    def get_recent_cache_csize(self):
        return self.cont_cache.cumulative_length

    def get_paged_cache_csize(self):
        return self.paged_cache.cumulative_length

    def get_paged_cache(self):
        return self.paged_cache

    def is_inference_mode(self):
        return self.current_mode == Mode.INFERENCE

    def is_prefill_mode(self):
        return self.current_mode == Mode.PREFILL

    def is_start_mode(self):
        return self.current_mode == Mode.START

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        kv_offset = 0
        query_length = cache_position.shape[0]
        past_seen = self.get_seq_length()
        return query_length + past_seen, kv_offset

    def get_seq_length(self) -> int:
        return self.cumulative_length

    def get_max_cache_shape(self) -> int:
        return self.paged_cache.max_context_length


class DMSCache(Cache):
    """HuggingFace-compatible DMS cache wrapping combined cache layers."""

    def __init__(
        self,
        dms_window_size: int,
        max_context_length: int,
        offloading: bool = False,
        offload_only_non_sliding: bool = False,
        accommodate_min_initial_context_length: int = 4096,
        disable_eviction: bool = False,
        block_size: int = 256,
    ):
        import functools
        super().__init__(
            layer_class_to_replicate=functools.partial(  # type: ignore
                DMSCombinedCacheLayer,
                dms_window_size=dms_window_size,
                max_context_length=max_context_length,
                accommodate_min_initial_context_length=accommodate_min_initial_context_length,
                disable_eviction=disable_eviction,
                block_size=block_size,
            ),
            offloading=offloading,
            offload_only_non_sliding=offload_only_non_sliding,
        )
        self.current_mode = Mode.START

    def to_legacy_cache(self):
        raise NotImplementedError("Not supported")

    def _match_single_layer_mode(self, layer: DMSCombinedCacheLayer):
        if self.current_mode == Mode.PREFILL:
            layer.prefill_mode()
        elif self.current_mode == Mode.INFERENCE:
            layer.inference_mode()
        elif self.current_mode == Mode.START:
            layer.start_mode()

    def _match_all_layers_mode(self):
        for layer in self.layers:
            self._match_single_layer_mode(layer)  # type: ignore

    def prefill_mode(self):
        self.current_mode = Mode.PREFILL
        self._match_all_layers_mode()

    def inference_mode(self):
        self.current_mode = Mode.INFERENCE
        self._match_all_layers_mode()

    def is_prefill_mode(self):
        return self.current_mode == Mode.PREFILL

    def is_inference_mode(self):
        return self.current_mode == Mode.INFERENCE

    def is_start_mode(self):
        return self.current_mode == Mode.START

    @classmethod
    def from_legacy_cache(cls, past_key_values):
        raise NotImplementedError("Not supported")

    def early_initialization(self, batch_size, num_heads, head_dim, dtype, device):
        return None

    def __iter__(self):
        raise NotImplementedError("Not supported")

    def __getitem__(self, layer_idx: int):
        while layer_idx >= len(self.layers):
            self.layers.append(self.layer_class_to_replicate())  # type: ignore
            self._match_single_layer_mode(self.layers[-1])  # type: ignore
        return self.layers[layer_idx]

    def __setitem__(self, layer_idx: int, value: DMSCombinedCacheLayer):
        while layer_idx >= len(self.layers):
            self.layers.append(self.layer_class_to_replicate())  # type: ignore
        self.layers[layer_idx] = value
        self._match_single_layer_mode(self.layers[layer_idx])  # type: ignore

    def get_cr(self, get_per_layer_cr: bool = False) -> float | tuple[float, list[float]]:
        per_elem = []
        for layer in self.layers:
            typed_layer: DMSCombinedCacheLayer = layer  # type: ignore
            cum_seq_len = typed_layer.get_seq_length()
            if typed_layer.paged_cache.cache_seq_lengths is None:
                return 1.0
            sizes = typed_layer.paged_cache.cache_seq_lengths.cpu()
            frac = sizes / max(cum_seq_len, 1)
            per_elem.append(frac)

        per_elem = torch.stack(per_elem, dim=0)
        total_cr = 1 / per_elem.mean()

        if get_per_layer_cr:
            per_layer_cr = 1 / per_elem.mean(dim=-1)
            return total_cr.item(), per_layer_cr.tolist()
        else:
            return total_cr.item()
