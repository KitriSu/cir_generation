import torch


class Diffusion:
    def __init__(
        self,
        T=1000,
        beta_start=1e-4,
        beta_end=0.02,
        device="cuda",
    ):
        self.T = T
        self.device = device

        self.betas = torch.linspace(beta_start, beta_end, T, device=device)
        self.alphas = 1.0 - self.betas
        self.alphas_bar = torch.cumprod(self.alphas, dim=0)

        self.sqrt_alphas = torch.sqrt(self.alphas)
        self.sqrt_alphas_bar = torch.sqrt(self.alphas_bar)
        self.sqrt_one_minus_alphas_bar = torch.sqrt(1.0 - self.alphas_bar)

    def q_sample(self, z0, t, noise=None):
        if noise is None:
            noise = torch.randn_like(z0)

        a_bar = self.sqrt_alphas_bar[t].view(-1, 1, 1, 1)
        omab = self.sqrt_one_minus_alphas_bar[t].view(-1, 1, 1, 1)

        return a_bar * z0 + omab * noise

    def predict_x0_from_eps(self, zt, t, eps):
        """
        zt = sqrt(a_bar) * z0 + sqrt(1-a_bar) * eps
        => z0 = (zt - sqrt(1-a_bar)*eps) / sqrt(a_bar)
        """
        a_bar = self.sqrt_alphas_bar[t].view(-1, 1, 1, 1)
        omab = self.sqrt_one_minus_alphas_bar[t].view(-1, 1, 1, 1)
        return (zt - omab * eps) / a_bar

    def p_sample(self, zt, t, eps_pred, noise=None):
        """
        One DDPM reverse step using epsilon prediction.
        t: int scalar timestep
        """
        if noise is None:
            noise = torch.randn_like(zt)

        beta_t = self.betas[t]
        alpha_t = self.alphas[t]
        alpha_bar_t = self.alphas_bar[t]

        coef = (1.0 - alpha_t) / torch.sqrt(1.0 - alpha_bar_t)
        mean = (zt - coef * eps_pred) / torch.sqrt(alpha_t)

        if t > 0:
            return mean + torch.sqrt(beta_t) * noise
        else:
            return mean