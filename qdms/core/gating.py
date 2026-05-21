"""Gumbel-sigmoid gating for differentiable DMS eviction decisions."""

import torch


def get_gating_with_noise(gating_weights: torch.Tensor, noise: torch.Tensor, tau: float):
    """Apply Gumbel noise to gating weights and return discretized decisions.

    Uses the straight-through estimator trick: the forward pass uses hard
    decisions while the backward pass propagates gradients through the soft
    sigmoid probability.

    Args:
        gating_weights: Raw logits for eviction decisions, shape [..., num_kv_heads, seq].
        noise: Gumbel noise tensor of same shape as gating_weights.
        tau: Temperature for the sigmoid. Lower values sharpen decisions.

    Returns:
        Tuple of (probs, discretized_decisions, logits) where:
        - probs: sigmoid(logits) in [0, 1]
        - discretized: hard decisions with STE gradient (same shape as probs)
        - logits: (gating_weights + noise) / tau
    """
    assert gating_weights.shape == noise.shape, (
        f"gating_weights.shape: {gating_weights.shape} != noise.shape: {noise.shape}"
    )

    logits = (gating_weights + noise) / tau
    probs = torch.nn.functional.sigmoid(logits)
    discretized = (probs > 0.5).to(probs.dtype) - probs.detach() + probs

    return probs, discretized, logits
