"""Data pipeline for DMS training: dataset loading, tokenization, blending, and concatenation.

To add a new dataset:
1. Define a filter_fn and extract_fn for your dataset
2. Create a DatasetInfo instance at the bottom of this file
3. Reference it by name in your YAML config's data.blend field
   (e.g. "MyNewDataset:0.5,OpenR1Math220k:0.5")
"""

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
from datasets import Dataset, load_dataset, load_from_disk
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase

from qdms.core.logging import get_logger

logger = get_logger("Data")

_CACHE_DIR_NAME = "datasets_cache"
_CACHE_PLAIN = "plain"
_CACHE_TOKENIZED = "tokenized"
_CACHE_SHUFFLED = "shuffled"
_CACHE_CONCATENATED = "concatenated"

_DEFAULT_FILTER_NUM_PROC = 8
_DEFAULT_TOKENIZE_NUM_PROC = 32


def _get_module_dir() -> Path:
    return Path(__file__).parent


def _load_or_create_cached_dataset(
    cache_path: Path,
    create_fn: Callable[[], Dataset],
    description: str,
    caching_enabled: bool,
) -> Dataset:
    if caching_enabled and cache_path.exists():
        logger.info(f"Loading {description} from cache: {cache_path}")
        return cast(Dataset, load_from_disk(str(cache_path)))

    logger.info(f"Processing {description}")
    dataset = create_fn()

    if caching_enabled:
        logger.info(f"Saving {description} to cache: {cache_path}")
        dataset.save_to_disk(str(cache_path))

    return dataset


@dataclass
class ConfiguredTokenizer:
    """A tokenizer with pre-configured kwargs for chat template and encoding.

    Attributes:
        tokenizer: The underlying HuggingFace tokenizer.
        apply_chat_template_kwargs: Additional kwargs for apply_chat_template.
        encode_kwargs: Additional kwargs for encode.
    """

    tokenizer: PreTrainedTokenizerBase
    apply_chat_template_kwargs: dict[str, Any] = field(default_factory=dict)
    encode_kwargs: dict[str, Any] = field(default_factory=dict)

    def apply_chat_template(self, conversation: list[dict[str, str]]) -> str:
        return cast(str, self.tokenizer.apply_chat_template(
            conversation, tokenize=False, **self.apply_chat_template_kwargs
        ))

    def encode(self, prompt: str) -> list[int]:
        return self.tokenizer.encode(prompt, **self.encode_kwargs)

    def decode(self, token_ids: list[int]) -> str:
        return cast(str, self.tokenizer.decode(token_ids))

    def get_hash(self) -> str:
        config = {
            "tokenizer": self.tokenizer.name_or_path,
            "apply_chat_template_kwargs": self.apply_chat_template_kwargs,
            "encode_kwargs": self.encode_kwargs,
        }
        return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


@dataclass
class DatasetInfo:
    """Configuration for loading and processing a dataset.

    To add a new dataset, create a DatasetInfo instance with:
    - args/kwargs for HuggingFace load_dataset
    - filter_fn to select relevant samples
    - extract_fn to transform samples into chat format

    See dataset definitions at the bottom of this file for examples.

    Attributes:
        args: Positional arguments for load_dataset.
        kwargs: Keyword arguments for load_dataset.
        filter_fn: Function to filter dataset samples.
        extract_fn: Function to extract/transform samples into chat format.
        caching_enabled: Whether to cache intermediate results to disk.
    """

    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    filter_fn: Callable[[Any], bool]
    extract_fn: Callable[[Any], Any]
    caching_enabled: bool = True

    def get_str_identifier(self) -> str:
        identifier_parts = {
            "args": self.args,
            "kwargs": self.kwargs,
            "filter_fn": self.filter_fn.__name__,  # type: ignore
            "extract_fn": self.extract_fn.__name__,  # type: ignore
        }
        return json.dumps(identifier_parts, sort_keys=True)

    def get_hash(self) -> str:
        return hashlib.sha256(self.get_str_identifier().encode()).hexdigest()

    def _get_cache_base_path(self) -> Path:
        return _get_module_dir() / _CACHE_DIR_NAME / self.get_hash()

    def _load_plain_dataset(self) -> Dataset:
        cache_path = self._get_cache_base_path() / _CACHE_PLAIN

        def create_dataset() -> Dataset:
            dataset = load_dataset(*self.args, **self.kwargs)
            dataset = dataset.filter(self.filter_fn, num_proc=_DEFAULT_FILTER_NUM_PROC)
            dataset = dataset.map(self.extract_fn, num_proc=_DEFAULT_FILTER_NUM_PROC)
            return dataset

        return _load_or_create_cached_dataset(
            cache_path=cache_path,
            create_fn=create_dataset,
            description=f"plain dataset {self.get_str_identifier()}",
            caching_enabled=self.caching_enabled,
        )

    def _tokenize_dataset(self, dataset: Dataset, configured_tokenizer: ConfiguredTokenizer) -> Dataset:
        cache_path = (
            self._get_cache_base_path() / _CACHE_TOKENIZED / configured_tokenizer.get_hash()
        )

        def create_tokenized() -> Dataset:
            def apply_tokenizer(sample: dict[str, Any]) -> dict[str, Any]:
                conversation = sample["conversation"]
                prompt = configured_tokenizer.apply_chat_template(conversation)
                encoded_prompt = configured_tokenizer.encode(prompt)
                return {
                    "conversation": conversation,
                    "prompt": prompt,
                    "encoded_prompt": encoded_prompt,
                }

            return dataset.map(apply_tokenizer, num_proc=_DEFAULT_TOKENIZE_NUM_PROC)

        return _load_or_create_cached_dataset(
            cache_path=cache_path,
            create_fn=create_tokenized,
            description=f"tokenized dataset {self.get_str_identifier()}",
            caching_enabled=self.caching_enabled,
        )

    def _shuffle_dataset(
        self, dataset: Dataset, configured_tokenizer: ConfiguredTokenizer, shuffle_seed: int
    ) -> Dataset:
        cache_path = (
            self._get_cache_base_path()
            / _CACHE_SHUFFLED
            / configured_tokenizer.get_hash()
            / f"shuffle_seed_{shuffle_seed}"
        )

        return _load_or_create_cached_dataset(
            cache_path=cache_path,
            create_fn=lambda: dataset.shuffle(seed=shuffle_seed),
            description=f"shuffled dataset {self.get_str_identifier()}",
            caching_enabled=self.caching_enabled,
        )

    def _concatenate_dataset(
        self,
        dataset: Dataset,
        configured_tokenizer: ConfiguredTokenizer,
        shuffle_seed: int | None,
        concat_up_to: int,
        concat_always_start_new: bool,
    ) -> Dataset:
        cache_path = (
            self._get_cache_base_path()
            / _CACHE_CONCATENATED
            / configured_tokenizer.get_hash()
            / f"shuffle_seed_{shuffle_seed}"
            / f"concat_up_to_{concat_up_to}"
            / f"always_start_new_{concat_always_start_new}"
        )

        def create_concatenated() -> Dataset:
            concatenated_samples: list[dict[str, Any]] = []
            current_context: dict[str, Any] = {
                "prompt": "",
                "encoded_prompt": [],
                "num_samples": 0,
            }

            for sample in tqdm(dataset, desc="Concatenating dataset"):
                current_context["prompt"] += sample["prompt"]
                current_context["encoded_prompt"] += sample["encoded_prompt"]
                current_context["num_samples"] += 1

                while len(current_context["encoded_prompt"]) >= concat_up_to:
                    full_encoded = current_context["encoded_prompt"]
                    current_context["encoded_prompt_untrimmed"] = full_encoded
                    current_context["encoded_prompt"] = full_encoded[:concat_up_to]
                    concatenated_samples.append(current_context)

                    remaining_tokens = full_encoded[concat_up_to:]
                    current_context = {"prompt": "", "encoded_prompt": [], "num_samples": 0}

                    if not concat_always_start_new and remaining_tokens:
                        current_context["encoded_prompt"] = remaining_tokens
                        current_context["num_samples"] = 1

            result = Dataset.from_list(concatenated_samples)
            logger.info(f"Created concatenated dataset with {len(result)} samples")
            return result

        return _load_or_create_cached_dataset(
            cache_path=cache_path,
            create_fn=create_concatenated,
            description=f"concatenated dataset {self.get_str_identifier()}",
            caching_enabled=self.caching_enabled,
        )

    def get_dataset(
        self,
        configured_tokenizer: ConfiguredTokenizer,
        concat_up_to: int | None,
        concat_always_start_new: bool = True,
        shuffle_seed: int | None = None,
    ) -> Dataset:
        dataset = self._load_plain_dataset()
        dataset = self._tokenize_dataset(dataset, configured_tokenizer)
        if shuffle_seed is not None:
            dataset = self._shuffle_dataset(dataset, configured_tokenizer, shuffle_seed)
        if concat_up_to is not None:
            dataset = self._concatenate_dataset(
                dataset,
                configured_tokenizer,
                shuffle_seed,
                concat_up_to,
                concat_always_start_new,
            )
        return dataset


@dataclass
class DataBlendElement:
    """A single dataset element with its blend weight."""

    dataset: DatasetInfo
    weight: float

    def __post_init__(self):
        assert self.weight > 0.0


class DataBlend:
    """Blends multiple datasets with configurable weights.

    The blend assigns each dataset a share of the total training samples
    proportional to its weight, then interleaves samples using weighted
    round-robin sampling.

    Args:
        data_blend_elements: List of (dataset, weight) tuples.
        configured_tokenizer: Tokenizer for encoding.
        train_samples: Total number of training samples to produce.
        seed: Random seed for shuffling.
        concat_up_to: Concatenate samples to this target length in tokens.
        concat_always_start_new: If True, discard overflow tokens instead of carrying them.
    """

    def __init__(
        self,
        data_blend_elements: list[DataBlendElement],
        configured_tokenizer: ConfiguredTokenizer,
        train_samples: int,
        seed: int = 42,
        concat_up_to: int | None = None,
        concat_always_start_new: bool = True,
    ):
        self.configured_tokenizer = configured_tokenizer
        logger.info(f"Configured tokenizer: {self.configured_tokenizer}")
        logger.info(f"Initializing DataBlend with {len(data_blend_elements)} data blend elements")

        self.dataset_weights: list[float] = []
        self.datasets: list[Dataset] = []
        self.dataset_iterators: list[int] = []

        for dbe in tqdm(data_blend_elements, desc="Processing data blend elements"):
            logger.info(f"Data blend element: {dbe.dataset.get_str_identifier()}")
            logger.info(f"Data blend element weight: {dbe.weight}")
            self.dataset_weights.append(dbe.weight)
            self.datasets.append(
                dbe.dataset.get_dataset(
                    configured_tokenizer=self.configured_tokenizer,
                    concat_up_to=concat_up_to,
                    shuffle_seed=seed,
                    concat_always_start_new=concat_always_start_new,
                )
            )
            self.dataset_iterators.append(0)

        self.normalized_weights = np.array(self.dataset_weights, dtype=np.float64)
        self.normalized_weights /= self.normalized_weights.sum()

        self.sample_mapping: list[int] = []
        for i, nw in enumerate(self.normalized_weights):
            nw = nw.item()
            self.sample_mapping.append(np.full(int(nw * train_samples), i))  # type: ignore

        self.sample_mapping = np.concatenate(self.sample_mapping, axis=0)  # type: ignore
        rng = np.random.default_rng(seed=seed)
        rng.shuffle(self.sample_mapping)

        logger.info(f"DataBlend total samples: {len(self)}")

    def __len__(self) -> int:
        return len(self.sample_mapping)

    def __getitem__(self, index: int) -> dict[str, Any]:
        ds_idx = self.sample_mapping[index]
        ds_sample_idx = self.dataset_iterators[ds_idx]
        ds_sample_idx %= len(self.datasets[ds_idx])

        ds_sample = self.datasets[ds_idx][ds_sample_idx]
        self.dataset_iterators[ds_idx] += 1

        input_ids = np.array(ds_sample["encoded_prompt"], dtype=np.int64)

        return {
            "input_ids": input_ids,
            "attention_mask": np.ones_like(input_ids, dtype=bool),
        }


# =============================================================================
# Built-in dataset definitions
# =============================================================================


def _openr1_math_220k_filter_fn(ds_elem: Any) -> bool:
    return any(ds_elem["correctness_math_verify"])


def _openr1_math_220k_extract_fn(ds_elem: Any) -> dict[str, Any]:
    problem = ds_elem["problem"]
    solution = None
    for gen, correctness in zip(ds_elem["generations"], ds_elem["correctness_math_verify"], strict=True):
        if correctness:
            solution = gen
            break

    assert solution is not None

    return {
        "conversation": [
            {"role": "user", "content": problem},
            {"role": "assistant", "content": solution},
        ]
    }


OpenR1Math220k = DatasetInfo(
    args=("open-r1/OpenR1-Math-220k",),
    kwargs={"split": "train"},
    filter_fn=_openr1_math_220k_filter_fn,
    extract_fn=_openr1_math_220k_extract_fn,
    caching_enabled=True,
)


_DATASET_REGISTRY: dict[str, DatasetInfo] = {
    "OpenR1Math220k": OpenR1Math220k,
}


def parse_blend_string(
    blend_str: str,
    registry: dict[str, DatasetInfo] | None = None,
) -> list[DataBlendElement]:
    """Parse a blend string like "OpenR1Math220k:1.0,MyDataset:0.5" into DataBlendElements."""
    if registry is None:
        registry = _DATASET_REGISTRY
    elements = []
    for part in blend_str.split(","):
        part = part.strip()
        if not part:
            continue
        name, weight_str = part.rsplit(":", 1)
        name = name.strip()
        weight = float(weight_str.strip())
        if name not in registry:
            raise ValueError(f"Unknown dataset: {name}. Available: {list(registry.keys())}")
        elements.append(DataBlendElement(dataset=registry[name], weight=weight))
    return elements
