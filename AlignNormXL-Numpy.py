# ======================================================
# AlignNorm-XL Optimizer (Standalone)
# ======================================================
import numpy as np
class AlignNormXL:
    """
    Standalone optimizer that merges normalized gradient scaling,
    gradient–moment alignment, per-dimension adaptation, and Lookahead-style
    smoothing. Used here as the proposed optimizer for the well-defined quadratic
    benchmark.
    """
    def __init__(self,
                 lr=3e-3,
                 lr_min=1e-8,
                 lr_max=1.0,
                 eps=1e-8,
                 gamma_base=0.3,
                 alpha_align=1.0,
                 gamma_min=0.2,
                 gamma_rho=0.95,
                 beta1=0.9,
                 beta2=0.99,
                 ada_eps=1e-8,
                 factor_clip=(0.25, 4.0),
                 lax_k=20,
                 lax_gamma=0.9,
                 gacc_damp=1e-6,
                 max_step_norm=10.0):

        self.lr = lr
        self.lr_min = lr_min
        self.lr_max = lr_max
        self.eps = eps
        self.gamma_base = gamma_base
        self.alpha_align = alpha_align
        self.gamma_min = gamma_min
        self.gamma_rho = gamma_rho
        self.beta1 = beta1
        self.beta2 = beta2
        self.ada_eps = ada_eps
        self.factor_clip = factor_clip
        self.lax_k = lax_k
        self.lax_gamma = lax_gamma
        self.gacc_damp = gacc_damp
        self.max_step_norm = max_step_norm
        self._inited = False

    def _init_states(self, x):
        self.m = np.zeros_like(x)
        self.v = np.zeros_like(x)
        self.prev_m = np.zeros_like(x)
        self.gamma_ema = self.gamma_base
        self.phi = x.copy()
        self.t = 0
        self.beta1_pow = 1.0
        self.beta2_pow = 1.0
        self._inited = True

    def step(self, x, g):
        if not self._inited:
            self._init_states(x)

        self.t += 1
        self.beta1_pow *= self.beta1
        self.beta2_pow *= self.beta2

        # normalized gradient
        g_norm = g / (np.linalg.norm(g) + self.eps)

        # alignment coefficient
        denom = (np.linalg.norm(g) * np.linalg.norm(self.prev_m) + self.eps)
        c = 0.0 if denom == 0.0 else abs(float(np.dot(g, self.prev_m))) / denom

        # gamma modulation
        gamma_raw = self.gamma_base * (1.0 + self.alpha_align * c)
        gamma_raw = np.clip(gamma_raw, 0.0, 1.0)
        self.gamma_ema = self.gamma_rho * self.gamma_ema + (1.0 - self.gamma_rho) * gamma_raw
        gamma = float(np.clip(self.gamma_ema, self.gamma_min, 1.0))

        # second moment
        self.v = self.beta2 * self.v + (1.0 - self.beta2) * (g * g)
        self.v += self.gacc_damp
        v_hat = self.v / (1.0 - self.beta2_pow + self.eps)

        # scale normalized gradient
        mag_proxy = np.sqrt(np.maximum(np.mean(v_hat), 0.0) + self.eps)
        g_norm_scaled = g_norm * mag_proxy

        # hybrid gradient
        g_star = (1.0 - gamma) * g_norm_scaled + gamma * g

        # momentum update
        self.m = self.beta1 * self.m + (1.0 - self.beta1) * g_star
        m_hat = self.m / (1.0 - self.beta1_pow + self.eps)

        # curvature factor
        sqrt_v = np.sqrt(v_hat + self.eps)
        mean_sqrt = np.mean(sqrt_v) + self.eps
        factor = sqrt_v / mean_sqrt
        factor = np.clip(factor, self.factor_clip[0], self.factor_clip[1])

        # per-dimension learning rate
        denom2 = np.sqrt(v_hat) + self.ada_eps
        eta = self.lr * factor / (denom2 + self.eps)
        eta = np.clip(eta, self.lr_min, self.lr_max)

        # compute step with clipping
        step = eta * m_hat
        step_norm = np.linalg.norm(step)
        if step_norm > self.max_step_norm:
            step *= (self.max_step_norm / (step_norm + self.eps))

        x_new = x - step

        # Lookahead-style anchoring
        if self.lax_k > 0 and (self.t % self.lax_k == 0):
            self.phi = self.lax_gamma * x_new + (1 - self.lax_gamma) * self.phi
            x_new = self.phi.copy()

        self.prev_m = m_hat.copy()
        return x_new
