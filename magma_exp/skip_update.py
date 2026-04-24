"""
SkipUpdate Optimizer
====================
Based on "On Surprising Effectiveness of Masking Updates in Adaptive Optimizers"
(Google + Northwestern University, ICLR 2025 submission / arXiv 2024).

Algorithm: SkipUpdate (Basic Magma variant)
- For each parameter block b, sample m_t^(b) ~ Bernoulli(p)
- Momentum is ALWAYS updated (dense momentum update)
- If m_t^(b) = 0: skip parameter update (restore old value, momentum already updated)
- If m_t^(b) = 1: apply update with unbiased correction scale s = 1/p
  -> θ_{t+1}^(b) = θ_t^(b) - s * m_t^(b) * Δ_t^(b)

This introduces implicit curvature regularization:
  sum_b [ (1-p)/(2p) * (Δ_t^(b))^T * H_bb(θ_t) * Δ_t^(b) ]
which biases optimization toward flatter minima.

Usage:
    from magma_exp.skip_update import SkipUpdateAdam
    optimizer = SkipUpdateAdam(model.parameters(), lr=1e-3, skip_prob=0.5)
"""

import torch
from torch.optim import Adam


class SkipUpdateAdam(Adam):
    """
    Adam optimizer with random parameter-block skipping (SkipUpdate from Magma paper).

    Args:
        params: iterable of parameters or param groups
        lr (float): learning rate (default: 1e-3)
        betas (Tuple[float, float]): coefficients for computing running averages (default: (0.9, 0.999))
        eps (float): term added for numerical stability (default: 1e-8)
        weight_decay (float): weight decay (L2 penalty) (default: 0)
        skip_prob (float): probability p that a parameter block IS updated (i.e., NOT skipped).
                           A block is skipped with probability (1 - skip_prob).
                           Default: 0.5  (50% blocks skipped per step)
        unbiased_correction (bool): if True, apply scale factor s = 1/p to ensure unbiased updates.
                                     Default: True
    """

    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8,
                 weight_decay=0, skip_prob=0.5, unbiased_correction=True):
        assert 0.0 < skip_prob <= 1.0, "skip_prob must be in (0, 1]"
        self.skip_prob = skip_prob
        self.unbiased_correction = unbiased_correction
        # scale factor = 1/p for unbiased correction
        self.scale = 1.0 / skip_prob if unbiased_correction else 1.0
        super().__init__(params, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

    @torch.no_grad()
    def step(self, closure=None):
        """
        Performs a single optimization step with random block masking.

        Steps:
        1. Save current parameter values (θ_old)
        2. Run full Adam step (momentum gets updated, θ_new computed)
        3. For each block:
           - Sample m ~ Bernoulli(skip_prob)
           - If m=1: apply scaled update: θ = θ_old + scale * (θ_new - θ_old)
           - If m=0: restore θ_old (momentum already updated — dense momentum)
        """
        # Step 1: Save old parameter snapshots
        old_params = []
        for group in self.param_groups:
            group_old = []
            for p in group['params']:
                if p.requires_grad:
                    group_old.append(p.data.clone())
                else:
                    group_old.append(None)
            old_params.append(group_old)

        # Step 2: Full Adam step (updates both momentum AND parameters)
        loss = super().step(closure)

        # Step 3: Apply random block masking with unbiased correction
        for group_idx, group in enumerate(self.param_groups):
            for param_idx, p in enumerate(group['params']):
                if not p.requires_grad:
                    continue
                old_data = old_params[group_idx][param_idx]
                if old_data is None:
                    continue

                # Sample mask for this block: 1 = update, 0 = skip
                mask = torch.bernoulli(
                    torch.tensor(self.skip_prob, device=p.device)
                ).item()  # scalar: 0.0 or 1.0

                if mask == 1.0:
                    # Apply unbiased scaled update:
                    # θ = θ_old + scale * (θ_new - θ_old)
                    # When scale=1 (no correction), this is just θ_new (standard Adam)
                    delta = p.data - old_data
                    p.data.copy_(old_data + self.scale * delta)
                else:
                    # Skip: restore old parameters (momentum already updated above)
                    p.data.copy_(old_data)

        return loss

    def extra_repr(self):
        return (f"SkipUpdateAdam(skip_prob={self.skip_prob}, "
                f"unbiased_correction={self.unbiased_correction}, "
                f"scale={self.scale:.4f})")


# ---------------------------------------------------------------------------
# Quick smoke-test (run: python magma_exp/skip_update.py from project root)
# ---------------------------------------------------------------------------
if __name__ == '__main__':
    import torch.nn as nn

    print("=" * 60)
    print("SkipUpdateAdam - Smoke Test")
    print("=" * 60)

    torch.manual_seed(42)

    # Tiny MLP as surrogate GNN
    model = nn.Sequential(
        nn.Linear(16, 32),
        nn.ReLU(),
        nn.Linear(32, 1),
    )

    x = torch.randn(8, 16)
    y = torch.randn(8, 1)

    # --- Test SkipUpdateAdam ---
    opt_skip = SkipUpdateAdam(model.parameters(), lr=1e-3, skip_prob=0.5)

    losses_skip = []
    for step in range(20):
        opt_skip.zero_grad()
        pred = model(x)
        loss = nn.functional.mse_loss(pred, y)
        loss.backward()
        opt_skip.step()
        losses_skip.append(loss.item())

    print(f"\nSkipUpdateAdam  | init_loss={losses_skip[0]:.4f} | final_loss={losses_skip[-1]:.4f}")

    # --- Reset and test standard Adam ---
    torch.manual_seed(42)
    model2 = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 1))
    opt_adam = torch.optim.Adam(model2.parameters(), lr=1e-3)

    losses_adam = []
    for step in range(20):
        opt_adam.zero_grad()
        pred = model2(x)
        loss = nn.functional.mse_loss(pred, y)
        loss.backward()
        opt_adam.step()
        losses_adam.append(loss.item())

    print(f"Standard Adam   | init_loss={losses_adam[0]:.4f} | final_loss={losses_adam[-1]:.4f}")
    print("\nOptimizer repr:")
    print(opt_skip.extra_repr())
    print("\nSmoke test PASSED!")
