import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, kernel_size=1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.conv1(x)
        h = self.norm1(h)
        h = F.silu(h)

        h = self.conv2(h)
        h = self.norm2(h)

        return F.silu(h + self.skip(x))


class Encoder(nn.Module):
    """
    Input:  [B, 3, 40, 500]
    Output: mu, logvar each [B, 8, 10, 125]
    """
    def __init__(self, in_ch=3, latent_ch=8):
        super().__init__()

        self.block1 = nn.Sequential(
            ResBlock(in_ch, 64),
            ResBlock(64, 64),
        )

        self.down1 = nn.Conv2d(64, 128, kernel_size=4, stride=2, padding=1)   # 40x500 -> 20x250

        self.block2 = nn.Sequential(
            ResBlock(128, 128),
            ResBlock(128, 128),
        )

        self.down2 = nn.Conv2d(128, 256, kernel_size=4, stride=2, padding=1)  # 20x250 -> 10x125

        self.block3 = nn.Sequential(
            ResBlock(256, 256),
            ResBlock(256, 256),
        )

        self.to_mu = nn.Conv2d(256, latent_ch, kernel_size=3, padding=1)
        self.to_logvar = nn.Conv2d(256, latent_ch, kernel_size=3, padding=1)

    def forward(self, x):
        h = self.block1(x)
        h = self.down1(h)
        h = self.block2(h)
        h = self.down2(h)
        h = self.block3(h)

        mu = self.to_mu(h)
        logvar = self.to_logvar(h)
        return mu, logvar


class Decoder(nn.Module):
    """
    Input:  [B, 8, 10, 125]
    Output: [B, 3, 40, 500]
    """
    def __init__(self, latent_ch=8, out_ch=3):
        super().__init__()

        self.in_proj = nn.Conv2d(latent_ch, 256, kernel_size=3, padding=1)

        self.block1 = nn.Sequential(
            ResBlock(256, 256),
            ResBlock(256, 256),
        )

        self.up1 = nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1)  # 10x125 -> 20x250

        self.block2 = nn.Sequential(
            ResBlock(128, 128),
            ResBlock(128, 128),
        )

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=4, stride=2, padding=1)   # 20x250 -> 40x500

        self.block3 = nn.Sequential(
            ResBlock(64, 64),
            ResBlock(64, 64),
        )

        self.out = nn.Conv2d(64, out_ch, kernel_size=3, padding=1)

    def forward(self, z):
        h = self.in_proj(z)
        h = self.block1(h)
        h = self.up1(h)
        h = self.block2(h)
        h = self.up2(h)
        h = self.block3(h)
        x_hat = self.out(h)
        return x_hat


class VAE(nn.Module):
    def __init__(self, in_ch=3, latent_ch=8):
        super().__init__()
        self.enc = Encoder(in_ch=in_ch, latent_ch=latent_ch)
        self.dec = Decoder(latent_ch=latent_ch, out_ch=in_ch)

    def reparam(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        mu, logvar = self.enc(x)
        z = self.reparam(mu, logvar)
        x_hat = self.dec(z)
        return x_hat, mu, logvar, z


def vae_loss(x, x_hat, mu, logvar, kl_weight=1e-4):
    """
    CIR-aware VAE loss.
    x, x_hat: [B, 3, 40, 500]
    channel 0: a_re
    channel 1: a_im
    channel 2: tau
    """
    a_re = x[:, 0:1]
    a_im = x[:, 1:2]
    tau = x[:, 2:3]

    a_re_hat = x_hat[:, 0:1]
    a_im_hat = x_hat[:, 1:2]
    tau_hat = x_hat[:, 2:3]

    # 1) complex reconstruction
    loss_complex = F.l1_loss(a_re_hat, a_re) + F.l1_loss(a_im_hat, a_im)

    # 2) tau reconstruction
    loss_tau = F.l1_loss(tau_hat, tau)

    # 3) power reconstruction
    power = a_re ** 2 + a_im ** 2
    power_hat = a_re_hat ** 2 + a_im_hat ** 2
    loss_power = F.l1_loss(power_hat, power)

    # 4) path-energy consistency
    path_energy = power.sum(dim=-1)          # [B,1,40]
    path_energy_hat = power_hat.sum(dim=-1)
    loss_path = F.l1_loss(path_energy_hat, path_energy)

    # 5) KL
    kl = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())

    total = (
        1.0 * loss_complex
        + 0.5 * loss_tau
        + 0.2 * loss_power
        + 0.2 * loss_path
        + kl_weight * kl
    )

    stats = {
        "loss_total": total.item(),
        "loss_complex": loss_complex.item(),
        "loss_tau": loss_tau.item(),
        "loss_power": loss_power.item(),
        "loss_path": loss_path.item(),
        "loss_kl": kl.item(),
    }
    return total, stats