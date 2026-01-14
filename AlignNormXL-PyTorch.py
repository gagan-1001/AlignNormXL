import torch
from torch.optim import Optimizer

class AlignNormXL(Optimizer):
    """
    PyTorch implementation of AlignNorm-XL optimizer.
    Combines gradient normalization, alignment weighting,
    Adam-style second-moment estimation, per-parameter scaling,
    step clipping, and Lookahead-style smoothing.
    """

    def __init__(
        self, params,
        lr=3e-3,
        lr_min=1e-8, lr_max=1.0, eps=1e-8,
        gamma_base=0.3, alpha_align=1.0, gamma_min=0.2,
        gamma_rho=0.95,
        betas=(0.9, 0.99),
        ada_eps=1e-8,
        factor_clip=(0.25, 4.0),
        lax_k=10, lax_gamma=0.9,
        gacc_damp=1e-6,
        max_step_norm=10.0
    ):
        defaults = dict(
            lr=lr, lr_min=lr_min, lr_max=lr_max, eps=eps,
            gamma_base=gamma_base, alpha_align=alpha_align,
            gamma_min=gamma_min, gamma_rho=gamma_rho,
            betas=betas, ada_eps=ada_eps,
            factor_clip=factor_clip,
            lax_k=lax_k, lax_gamma=lax_gamma,
            gacc_damp=gacc_damp,
            max_step_norm=max_step_norm,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self):

        for group in self.param_groups:

            lr      = group["lr"]
            lr_min  = group["lr_min"]
            lr_max  = group["lr_max"]
            eps     = group["eps"]

            gamma_base   = group["gamma_base"]
            alpha_align  = group["alpha_align"]
            gamma_min    = group["gamma_min"]
            gamma_rho    = group["gamma_rho"]

            beta1, beta2 = group["betas"]
            ada_eps      = group["ada_eps"]

            factor_clip  = group["factor_clip"]
            lax_k        = group["lax_k"]
            lax_gamma    = group["lax_gamma"]
            gacc_damp    = group["gacc_damp"]
            max_step_norm= group["max_step_norm"]

            # iteration counter
            group["step"] = group.get("step", 0) + 1
            t = group["step"]

            for p in group["params"]:

                if p.grad is None:
                    continue

                g = p.grad

                # State initialization
                state = self.state[p]
                if len(state) == 0:
                    state["m"]        = torch.zeros_like(p)
                    state["v"]        = torch.zeros_like(p)
                    state["prev_m"]   = torch.zeros_like(p)
                    state["phi"]      = p.data.clone()
                    state["gamma_ema"]= torch.tensor(gamma_base, device=p.device)
                    state["beta1_pow"]= torch.tensor(1.0, device=p.device)
                    state["beta2_pow"]= torch.tensor(1.0, device=p.device)

                m          = state["m"]
                v          = state["v"]
                prev_m     = state["prev_m"]
                gamma_ema  = state["gamma_ema"]
                beta1_pow  = state["beta1_pow"]
                beta2_pow  = state["beta2_pow"]

                # Momentum powers
                beta1_pow.mul_(beta1)
                beta2_pow.mul_(beta2)

                # 1. Normalized gradient
                g_norm = g / (g.norm() + eps)

                # 2. Alignment coefficient
                denom = g.norm() * prev_m.norm() + eps
                c = (g * prev_m).sum().abs() / denom if denom > 0 else 0.0

                # 3. Gamma update (EMA)
                gamma_raw = gamma_base * (1 + alpha_align * c)
                gamma_raw = torch.clamp(gamma_raw, 0, 1)

                gamma_ema.mul_(gamma_rho).add_(gamma_raw * (1 - gamma_rho))
                gamma = torch.clamp(gamma_ema, gamma_min, 1.0)

                # 4. Second moment v
                v.mul_(beta2).addcmul_(g, g, value=(1 - beta2))
                v.add_(gacc_damp)

                v_hat = v / (1 - beta2_pow + eps)

                # 5. Magnitude proxy
                mag = torch.sqrt(v_hat.mean() + eps)
                g_norm_scaled = g_norm * mag

                # 6. Hybrid gradient
                g_star = (1 - gamma) * g_norm_scaled + gamma * g

                # 7. Momentum update
                m.mul_(beta1).add_(g_star, alpha=(1 - beta1))
                m_hat = m / (1 - beta1_pow + eps)

                # 8. Per-dimension factor
                sqrt_v = torch.sqrt(v_hat + eps)
                mean_sqrt = sqrt_v.mean() + eps

                factor = sqrt_v / mean_sqrt
                factor = torch.clamp(factor, factor_clip[0], factor_clip[1])

                eta = lr * factor / (sqrt_v + ada_eps)
                eta = torch.clamp(eta, lr_min, lr_max)

                # 9. Step
                step = eta * m_hat

                # step norm clipping
                sn = step.norm()
                if sn > max_step_norm:
                    step.mul_(max_step_norm / (sn + eps))

                p.data.add_(-step)

                # 10. Lookahead-style parameter interpolation
                if lax_k > 0 and (t % lax_k == 0):
                    phi = state["phi"]
                    phi.add_(p.data - phi, alpha=lax_gamma)
                    p.data.copy_(phi)

                # update previous momentum
                prev_m.copy_(m_hat)
