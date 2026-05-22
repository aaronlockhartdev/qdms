"""DMS training losses: logit distillation and language modeling cross-entropy."""

import torch
from torch.utils import checkpoint as torch_checkpoint


@torch.compile()
def distillation_loss(
    student_raw_logits: torch.Tensor,
    teacher_raw_logits: torch.Tensor,
    loss_mask: torch.Tensor,
    vocab_chunk: int,
) -> torch.Tensor:
    """Compute forward KL divergence distillation loss between student and teacher logits.

    Args:
        student_raw_logits: Student logits, shape [batch, seq, vocab].
        teacher_raw_logits: Teacher logits, shape [batch, seq, vocab].
        loss_mask: Boolean mask where True indicates positions to compute loss on.
        vocab_chunk: Chunk size for vocabulary processing (reduces peak memory).

    Returns:
        Scalar distillation loss.
    """
    assert student_raw_logits.ndim == 3
    assert teacher_raw_logits.shape == student_raw_logits.shape
    assert loss_mask.shape == student_raw_logits.shape[:2]
    assert loss_mask.dtype == torch.bool

    s_lse = torch.logsumexp(student_raw_logits.float(), dim=-1)
    t_lse = torch.logsumexp(teacher_raw_logits.float(), dim=-1)

    token_kl = torch.zeros_like(s_lse, dtype=torch.float32)
    vocab_size = student_raw_logits.shape[-1]

    for start in range(0, vocab_size, vocab_chunk):
        end = min(start + vocab_chunk, vocab_size)
        s_chunk = student_raw_logits[..., start:end]
        t_chunk = teacher_raw_logits[..., start:end]
        s_logp = s_chunk.float() - s_lse[:, :, None]
        t_logp = t_chunk.float() - t_lse[:, :, None]
        token_kl = token_kl + (s_logp.exp() * (s_logp - t_logp)).sum(dim=-1)

    denom = loss_mask.sum().clamp_min(1)
    token_kl = token_kl.masked_fill(~loss_mask, 0.0)
    return token_kl.sum() / denom


@torch.compile()
def calc_lm_loss(
    student_raw_logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    eos_mask: torch.Tensor,
) -> torch.Tensor:
    """Compute language modeling cross-entropy loss for the student model."""
    assert student_raw_logits.ndim == 3
    assert input_ids.ndim == 2
    assert attention_mask.dtype == torch.bool
    assert eos_mask.dtype == torch.bool

    student_raw_logits = student_raw_logits[:, :-1, :]
    s_lse = torch.logsumexp(student_raw_logits, dim=-1)
    target_ids = input_ids[:, 1:]
    source_raw_logits = student_raw_logits.gather(dim=-1, index=target_ids[:, :, None])[:, :, 0]

    assert source_raw_logits.shape == s_lse.shape
    source_logp = source_raw_logits - s_lse

    neg_loss_mask = torch.logical_or(~attention_mask[:, :-1], ~attention_mask[:, 1:])
    neg_loss_mask = torch.logical_or(neg_loss_mask, ~eos_mask[:, :-1])
    source_logp = source_logp.masked_fill(neg_loss_mask, 0.0)

    return -source_logp.sum() / (~neg_loss_mask).sum().clamp_min(1)
