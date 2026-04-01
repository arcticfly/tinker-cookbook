"""
Minimal demo: KL divergence calculation and KL-penalized reward adjustment.

This mirrors the patterns used in tinker_cookbook/rl/metrics.py but with
synthetic data so it runs standalone (no API or GPU needed).

Key ideas:
  - KL(current || base) ≈ E[log p_current - log p_base]  (v1, first-order)
  - KL(current || base) ≈ 0.5 * E[(log p_current - log p_base)^2]  (v2, second-order)
  - Advantages are adjusted by subtracting per-token KL relative to the batch mean,
    which penalizes the policy for drifting from the base model.
"""

import torch


def compute_kl_metrics(
    sampling_logprobs: torch.Tensor,
    training_logprobs: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    """Compute KL divergence between sampling (old) and training (current) policies.

    This is the "sample-train" KL used to monitor policy drift during a training step.
    Mirrors tinker_cookbook/rl/metrics.py:compute_kl_sample_train.

    Args:
        sampling_logprobs: Log-probs under the policy that generated the rollout.
        training_logprobs: Log-probs under the current training policy.
        mask: Binary mask indicating action tokens (1) vs padding/prompt tokens (0).
    """
    action_mask = mask > 0
    diff = sampling_logprobs[action_mask] - training_logprobs[action_mask]

    kl_v1 = diff.mean().item()                # first-order approximation
    kl_v2 = 0.5 * (diff**2).mean().item()     # second-order (chi-squared) approximation
    entropy = -sampling_logprobs[action_mask].mean().item()

    return {"kl_v1": kl_v1, "kl_v2": kl_v2, "entropy": entropy}


def adjust_advantages_with_kl_penalty(
    advantages: torch.Tensor,
    current_logprobs: torch.Tensor,
    base_logprobs: torch.Tensor,
    mask: torch.Tensor,
    kl_penalty_coef: float,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Adjust advantages by penalizing KL divergence from a base (reference) model.

    Mirrors tinker_cookbook/rl/metrics.py:incorporate_kl_penalty.

    The penalty for each token is:  coef * (avg_kl - per_token_kl)
    This encourages the policy to stay close to the base model: tokens where the
    policy has drifted more than average get their advantages reduced.

    Args:
        advantages: Per-token advantage estimates from the environment reward.
        current_logprobs: Log-probs of the sampled tokens under the current policy.
        base_logprobs: Log-probs of the sampled tokens under the base (reference) policy.
        mask: Binary mask for action tokens.
        kl_penalty_coef: Scaling factor for the KL penalty.

    Returns:
        Adjusted advantages and a metrics dict.
    """
    float_mask = mask.float()

    # Per-token log-prob difference: positive means current policy assigns higher
    # probability than base, i.e. policy has moved toward these tokens.
    logprob_diff = (current_logprobs - base_logprobs) * float_mask

    # Batch-average KL (mean over masked tokens)
    avg_kl = logprob_diff.sum() / float_mask.sum()

    # The penalty pushes advantages down for tokens where KL exceeds the average.
    kl_penalty = kl_penalty_coef * float_mask * (avg_kl - logprob_diff)
    adjusted = advantages + kl_penalty

    return adjusted, {"kl_policy_base": avg_kl.item()}


def main():
    torch.manual_seed(42)
    seq_len = 10

    # --- Synthetic data ---
    # Simulate a sequence where the first 3 tokens are prompt (mask=0)
    # and the remaining 7 are generated action tokens (mask=1).
    mask = torch.tensor([0, 0, 0, 1, 1, 1, 1, 1, 1, 1], dtype=torch.float32)

    # Log-probs from the policy that generated the rollout (sampling policy)
    sampling_logprobs = torch.randn(seq_len) * 0.5 - 2.0

    # Log-probs from the current training policy (slightly different after gradient steps)
    training_logprobs = sampling_logprobs + torch.randn(seq_len) * 0.1

    # Log-probs from the frozen base/reference model
    base_logprobs = sampling_logprobs + torch.randn(seq_len) * 0.2

    # Task reward-based advantages (e.g., from GRPO centering)
    advantages = torch.randn(seq_len) * 0.3

    # --- KL metrics (sample vs train) ---
    kl_metrics = compute_kl_metrics(sampling_logprobs, training_logprobs, mask)
    print("=== KL Metrics (sampling policy vs training policy) ===")
    for k, v in kl_metrics.items():
        print(f"  {k}: {v:.6f}")

    # --- Advantage adjustment with KL penalty ---
    print("\n=== Advantage Adjustment ===")
    print(f"  Original advantages (action tokens): {advantages[mask > 0].tolist()}")

    adjusted, penalty_metrics = adjust_advantages_with_kl_penalty(
        advantages, sampling_logprobs, base_logprobs, mask, kl_penalty_coef=0.1
    )
    print(f"  Adjusted advantages (action tokens): {adjusted[mask > 0].tolist()}")
    print(f"  KL(current || base): {penalty_metrics['kl_policy_base']:.6f}")

    delta = adjusted - advantages
    print(f"  Penalty delta (action tokens):       {delta[mask > 0].tolist()}")
    print(f"  Penalty delta (prompt tokens):       {delta[mask == 0].tolist()}  (should be zeros)")


if __name__ == "__main__":
    main()
