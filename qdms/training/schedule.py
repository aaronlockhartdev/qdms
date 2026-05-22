"""DMS schedule and Gumbel noise generation."""

import hashlib

import torch

from qdms.core import DMSTrainingStateAux


def get_gumbel_dist(dtype: torch.dtype, device: torch.device):
    return torch.distributions.gumbel.Gumbel(
        loc=torch.tensor(0.0, dtype=dtype, device=device),
        scale=torch.tensor(1.0, dtype=dtype, device=device),
        validate_args=None,
    )


def str_to_seed(text: str) -> int:
    return int(hashlib.sha256(text.encode()).hexdigest(), 16) % (2**32 - 1)


def get_dms_noise(dist, device: torch.device, dms_state: DMSTrainingStateAux):
    """Generate Gumbel noise for DMS training.

    Seeds the RNG from process_index, grad_acc_step, and current_step
    so that noise is deterministic and reproducible across distributed workers.
    """
    with torch.random.fork_rng(devices=[device], enabled=True):
        seed = str_to_seed(
            f"{dms_state.process_index}_{dms_state.grad_acc_step}_{dms_state.current_step}"
        )
        torch.manual_seed(seed)
        a, b = [dist.sample(sample_shape=dms_state.kv_cache_shape).bfloat16() for _ in range(2)]
        return a - b


def dms_schedule(
    step: int,
    dms_initial_cr: float,
    dms_final_cr: float,
    final_step: int | None = None,
    max_steps: int | None = None,
) -> tuple[float, float]:
    """Compute target eviction fraction and compression ratio for the current step.

    The CR increases linearly from initial_cr to final_cr over final_step steps.
    The target eviction fraction is 1 - 1/CR.

    Returns:
        Tuple of (target_frac_to_close, compression_ratio).
    """
    effective_max = final_step if final_step is not None else (max_steps or 1000)
    progress = min(step / effective_max, 1.0)
    cr = dms_initial_cr + (dms_final_cr - dms_initial_cr) * progress
    frac = 1 - (1 / cr)
    return frac, cr
