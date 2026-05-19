import os
import random
import csv
import math
import json

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from dataset import CIRDataset
from models.vae import VAE
from models.clip_text import CLIPTextEncoder
from models.condition import SchemaEncoder
from models.dit import LatentDiT
from diffusion import Diffusion


# =========================================================
# basic utils
# =========================================================
def set_seed(seed=42):
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tensor_stat_str(x):
    if not torch.is_tensor(x):
        return f"{type(x)}"
    x_cpu = x.detach().float()
    finite_mask = torch.isfinite(x_cpu)
    finite_count = finite_mask.sum().item()
    total_count = x_cpu.numel()
    if finite_count == 0:
        return f"shape={tuple(x.shape)} finite=0/{total_count}"
    xf = x_cpu[finite_mask]
    std = xf.std().item() if xf.numel() > 1 else 0.0
    return (
        f"shape={tuple(x.shape)} "
        f"finite={finite_count}/{total_count} "
        f"min={xf.min().item():.6e} "
        f"max={xf.max().item():.6e} "
        f"mean={xf.mean().item():.6e} "
        f"std={std:.6e}"
    )


def check_finite(name, x, step_info=""):
    if not torch.isfinite(x).all():
        print(f"\n[NaN/Inf detected] {name} {step_info}")
        print(tensor_stat_str(x))
        raise RuntimeError(f"{name} contains NaN/Inf")


def print_bad_gradient(named_params, step_info):
    for name, p in named_params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        if not torch.isfinite(g).all():
            print(f"\n[Bad gradient] {step_info} param={name}")
            gf_mask = torch.isfinite(g)
            if gf_mask.any():
                gf = g[gf_mask].float()
                std = gf.std().item() if gf.numel() > 1 else 0.0
                print(
                    f"  grad stats: "
                    f"min={gf.min().item():.6e}, "
                    f"max={gf.max().item():.6e}, "
                    f"mean={gf.mean().item():.6e}, "
                    f"std={std:.6e}"
                )
            else:
                print("  grad stats: no finite values")
            return name
    return None


def grad_global_norm(named_params):
    total = 0.0
    found = False
    device = None
    for _, p in named_params:
        if p.grad is None:
            continue
        g = p.grad.detach()
        device = g.device
        if not torch.isfinite(g).all():
            return torch.tensor(float("nan"), device=g.device)
        total += g.float().pow(2).sum()
        found = True
    if not found:
        if device is None:
            return torch.tensor(0.0)
        return torch.tensor(0.0, device=device)
    return total.sqrt()


def get_lrs(optimizer):
    return [pg["lr"] for pg in optimizer.param_groups]


def set_warmup_lrs(optimizer, base_lrs, step, warmup_steps):
    if warmup_steps <= 0:
        return
    scale = min(1.0, float(step + 1) / float(warmup_steps))
    for pg, base_lr in zip(optimizer.param_groups, base_lrs):
        pg["lr"] = base_lr * scale


def unwrap_model(model):
    return model.module if isinstance(model, torch.nn.DataParallel) else model


# =========================================================
# checkpoint / csv utils
# =========================================================
def load_model_state(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)
    return model


def load_train_checkpoint(model, ckpt_path, device):
    ckpt = torch.load(ckpt_path, map_location=device)
    if isinstance(ckpt, dict) and "model" in ckpt:
        model.load_state_dict(ckpt["model"])
    else:
        model.load_state_dict(ckpt)
    return ckpt


def init_csv(log_path):
    if not os.path.exists(log_path):
        with open(log_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "epoch",
                "train_loss",
                "train_diff",
                "train_phys",
                "val_loss",
                "val_diff",
                "val_phys",
                "lr_dit",
                "lr_schema",
            ])


def append_csv(log_path, row):
    with open(log_path, "a", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(row)


def get_best_val_from_csv(log_path):
    if not os.path.exists(log_path):
        return float("inf")

    best_val = float("inf")
    try:
        with open(log_path, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                if "val_loss" not in row:
                    continue
                try:
                    v = float(row["val_loss"])
                    if math.isfinite(v):
                        best_val = min(best_val, v)
                except Exception:
                    continue
    except Exception as e:
        print(f"Warning: failed to read best val from CSV: {e}")

    return best_val


# =========================================================
# normalization-aware helpers
# =========================================================
def denormalize_amp_tensor(x_norm, amp_scale):
    return x_norm * amp_scale


def denormalize_tau_tensor(tau_norm, tau_log_mean, tau_log_std, tau_eps=1e-12):
    tau_norm = tau_norm.clamp(-8.0, 8.0)
    tau_log = tau_norm * tau_log_std + tau_log_mean
    base = torch.tensor(10.0, device=tau_norm.device, dtype=tau_norm.dtype)
    tau = torch.pow(base, tau_log)
    tau = torch.clamp(tau - tau_eps, min=0.0)
    return tau


def masked_mean(x, mask, eps=1e-8):
    num = (x * mask).sum()
    den = mask.sum().clamp_min(eps)
    return num / den


def physics_loss(x_norm, amp_scale, tau_log_mean, tau_log_std):
    """
    x_norm: [B, 3, 40, 500]
      ch0 = normalized a_re
      ch1 = normalized a_im
      ch2 = normalized log-tau
    Physics is computed in denormalized physical space.
    """
    a_re = denormalize_amp_tensor(x_norm[:, 0], amp_scale)
    a_im = denormalize_amp_tensor(x_norm[:, 1], amp_scale)
    tau = denormalize_tau_tensor(x_norm[:, 2], tau_log_mean, tau_log_std)

    power = a_re**2 + a_im**2

    # valid region: non-trivial energy
    valid = (power > 1e-12).float()

    sparsity = power.mean()

    valid_t = valid[:, :, 1:] * valid[:, :, :-1]
    tau_smooth = masked_mean((tau[:, :, 1:] - tau[:, :, :-1]).abs(), valid_t)
    power_smooth = masked_mean((power[:, :, 1:] - power[:, :, :-1]).abs(), valid_t)

    valid_p = valid[:, 1:, :] * valid[:, :-1, :]
    tau_order = masked_mean((-(tau[:, 1:, :] - tau[:, :-1, :])).relu(), valid_p)

    power_decay = masked_mean((power[:, :, 1:] - power[:, :, :-1]).relu(), valid_t)

    energy = power.sum(dim=(1, 2))
    energy_reg = ((energy - energy.mean().detach()) ** 2).mean()

    return (
        1.0 * sparsity
        + 0.5 * tau_smooth
        + 1.0 * power_smooth
        + 0.5 * tau_order
        + 0.3 * power_decay
        + 0.01 * energy_reg
    )


def get_phys_weight(epoch):
    if epoch < 2:
        return 0.0
    elif epoch < 5:
        return 0.01
    elif epoch < 10:
        return 0.03
    else:
        return 0.05


# =========================================================
# main
# =========================================================
def main():
    set_seed(42)

    # -------------------------
    # paths
    # -------------------------
    base_dir = os.path.dirname(os.path.abspath(__file__))
    captions_root = os.path.join(base_dir, "../captions")
    schema_root = os.path.join(base_dir, "../quadriga_dataset")
    cir_root = os.path.join(base_dir, "../quadriga_dataset_windowed")
    ckpt_dir = os.path.join(base_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    log_path = os.path.join(ckpt_dir, "diffusion_history.csv")
    init_csv(log_path)

    dit_last_path = os.path.join(ckpt_dir, "dit_last.pt")
    schema_last_path = os.path.join(ckpt_dir, "schema_enc_last.pt")

    # -------------------------
    # device
    # -------------------------
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print("Using device:", device)
    if device == "cuda":
        print("Visible GPUs:", torch.cuda.device_count())
        for i in range(torch.cuda.device_count()):
            print(f"  cuda:{i} -> {torch.cuda.get_device_name(i)}")

    # stable first
    use_amp = False

    # -------------------------
    # datasets
    # -------------------------
    train_ds = CIRDataset(
        captions_root=captions_root,
        schema_root=schema_root,
        cir_root=cir_root,
        split="train",
        seed=42,
        verbose=True,
    )

    val_ds = CIRDataset(
        captions_root=captions_root,
        schema_root=schema_root,
        cir_root=cir_root,
        split="val",
        seed=42,
        verbose=True,
    )

    print(f"Train size: {len(train_ds)}")
    print(f"Val size:   {len(val_ds)}")

    amp_scale = float(train_ds.amp_scale)
    tau_log_mean = float(train_ds.tau_log_mean)
    tau_log_std = float(train_ds.tau_log_std)

    print(
        f"[norm] amp_scale={amp_scale:.6e}, "
        f"tau_log_mean={tau_log_mean:.6f}, "
        f"tau_log_std={tau_log_std:.6f}"
    )

    # -------------------------
    # loaders
    # -------------------------
    train_loader = DataLoader(
        train_ds,
        batch_size=4,
        shuffle=True,
        num_workers=4,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=2,
        shuffle=False,
        num_workers=4,
        pin_memory=(device == "cuda"),
        drop_last=False,
    )

    # -------------------------
    # models
    # -------------------------
    vae = VAE().to(device)
    vae_ckpt = torch.load(os.path.join(ckpt_dir, "vae.pt"), map_location=device)
    if isinstance(vae_ckpt, dict) and "model" in vae_ckpt:
        vae.load_state_dict(vae_ckpt["model"])
    else:
        vae.load_state_dict(vae_ckpt)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad = False

    clip = CLIPTextEncoder().to(device)
    clip.eval()
    for p in clip.parameters():
        p.requires_grad = False

    schema_enc = SchemaEncoder(
        in_dim=49,
        cond_dim=256,
        hidden_dim=256,
        dropout=0.1,
        out_scale=1.0,
    ).to(device)

    dit = LatentDiT(
        latent_channels=8,
        hidden=512,
        depth=8,
        heads=8,
        cond_dim=256,
        text_dim=clip.width,
        mlp_ratio=4.0,
        dropout=0.0,
        max_hw=(10, 125),
        schema_gain=0.1,
        cond_clip=10.0,
    ).to(device)

    if device == "cuda" and torch.cuda.device_count() >= 2:
        print("Using DataParallel on 2+ GPUs")
        schema_enc = torch.nn.DataParallel(schema_enc)
        dit = torch.nn.DataParallel(dit)

    optimizer = torch.optim.AdamW(
        [
            {"params": dit.parameters(), "lr": 3e-5},
            {"params": schema_enc.parameters(), "lr": 1e-5},
        ],
        betas=(0.9, 0.95),
        weight_decay=1e-4,
    )

    diffusion = Diffusion(T=1000, device=device)

    # -------------------------
    # resume
    # -------------------------
    start_epoch = 0
    global_step = 0
    best_val = get_best_val_from_csv(log_path)
    num_epochs = 25

    if os.path.exists(dit_last_path):
        print(f"Loading DiT checkpoint: {dit_last_path}")
        dit_ckpt = load_train_checkpoint(unwrap_model(dit), dit_last_path, device)
        if isinstance(dit_ckpt, dict):
            start_epoch = int(dit_ckpt.get("epoch", -1)) + 1
            global_step = int(dit_ckpt.get("global_step", 0))
            if "optimizer" in dit_ckpt:
                optimizer.load_state_dict(dit_ckpt["optimizer"])
                print("Loaded optimizer state from dit_last.pt")

    if os.path.exists(schema_last_path):
        print(f"Loading schema checkpoint: {schema_last_path}")
        _ = load_train_checkpoint(unwrap_model(schema_enc), schema_last_path, device)

    print(f"Resume start_epoch: {start_epoch}")
    print(f"Resume global_step: {global_step}")
    print(f"Recovered best_val: {best_val}")

    base_lrs = [pg["lr"] for pg in optimizer.param_groups]
    warmup_steps = 2000

    # -------------------------
    # training policy
    # -------------------------
    P_UNCOND = 0.10
    P_TEXT_ONLY = 0.40
    LATENT_SCALE = 1.0
    CLIP_GRAD_NORM = 0.3

    # -------------------------
    # training
    # -------------------------
    for epoch in range(start_epoch, num_epochs):
        dit.train()
        schema_enc.train()

        train_loss_sum = 0.0
        train_diff_sum = 0.0
        train_phys_sum = 0.0
        train_count = 0
        lambda_phys = get_phys_weight(epoch)

        print(f"\n========== Epoch {epoch:03d} / {num_epochs - 1:03d} ==========")

        for step, batch in enumerate(train_loader):
            step_info = f"[epoch={epoch:03d} step={step:05d}]"

            if global_step < warmup_steps:
                set_warmup_lrs(optimizer, base_lrs, global_step, warmup_steps)

            x = batch["x"].to(device, non_blocking=True)
            text = batch["text"]
            schema = batch["schema"].to(device, non_blocking=True)

            check_finite("x", x, step_info)
            check_finite("schema", schema, step_info)

            with torch.no_grad():
                mu, _ = vae.enc(x)
                mu = mu.float()
                check_finite("mu", mu, step_info)

                z0 = mu * LATENT_SCALE
                check_finite("z0", z0, step_info)

            B = z0.shape[0]
            t = torch.randint(0, diffusion.T, (B,), device=device)
            noise = torch.randn_like(z0)
            check_finite("noise", noise, step_info)

            zt = diffusion.q_sample(z0, t, noise)
            zt = zt.float()
            check_finite("zt", zt, step_info)

            u = torch.rand(B, device=device)

            mode_uncond = u < P_UNCOND
            mode_text_only = (u >= P_UNCOND) & (u < P_UNCOND + P_TEXT_ONLY)

            text_input = []
            for i in range(B):
                if mode_uncond[i]:
                    text_input.append("")
                else:
                    text_input.append(text[i])

            schema_input = schema.clone()
            schema_input[mode_text_only] = 0.0
            schema_input[mode_uncond] = 0.0
            check_finite("schema_input", schema_input, step_info)

            with torch.no_grad():
                text_feat, text_attn_mask = clip(text_input)
                text_feat = text_feat.float()
                check_finite("text_feat", text_feat, step_info)

            schema_feat = schema_enc(schema_input.float())
            schema_feat = schema_feat.float()
            check_finite("schema_feat", schema_feat, step_info)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_eps = dit(
                    z=zt,
                    t=t,
                    text_feat=text_feat,
                    schema_feat=schema_feat,
                    text_attn_mask=text_attn_mask,
                )

            pred_eps = pred_eps.float()
            check_finite("pred_eps", pred_eps, step_info)

            diff_loss = F.mse_loss(pred_eps, noise.float())
            check_finite("diff_loss", diff_loss, step_info)

            z0_pred = diffusion.predict_x0_from_eps(zt, t, pred_eps)
            z0_pred = z0_pred.float()
            check_finite("z0_pred", z0_pred, step_info)

            if lambda_phys > 0.0:
                z0_pred_for_dec = z0_pred.clamp(-5.0, 5.0)
                x_pred = vae.dec(z0_pred_for_dec / LATENT_SCALE)
                x_pred = x_pred.float()
                check_finite("x_pred", x_pred, step_info)

                phys = physics_loss(
                    x_pred,
                    amp_scale=amp_scale,
                    tau_log_mean=tau_log_mean,
                    tau_log_std=tau_log_std,
                ).float()
                check_finite("phys", phys, step_info)
            else:
                phys = torch.zeros((), device=device, dtype=torch.float32)

            loss = diff_loss + lambda_phys * phys
            check_finite("loss", loss, step_info)

            loss.backward()

            named_params = list(dit.named_parameters()) + [
                (f"schema_enc.{n}", p) for n, p in schema_enc.named_parameters()
            ]

            bad_name = print_bad_gradient(named_params, step_info)
            if bad_name is not None:
                raise RuntimeError(f"Found NaN/Inf gradient in {bad_name} {step_info}")

            grad_norm_before_clip = grad_global_norm(named_params)
            if not torch.isfinite(grad_norm_before_clip):
                raise RuntimeError(f"Gradient norm before clip became NaN/Inf {step_info}")

            torch.nn.utils.clip_grad_norm_(
                [p for _, p in named_params],
                max_norm=CLIP_GRAD_NORM,
            )

            grad_norm_after_clip = grad_global_norm(named_params)
            if not torch.isfinite(grad_norm_after_clip):
                raise RuntimeError(f"Gradient norm after clip became NaN/Inf {step_info}")

            optimizer.step()

            bs = x.size(0)
            train_loss_sum += loss.item() * bs
            train_diff_sum += diff_loss.item() * bs
            train_phys_sum += phys.item() * bs
            train_count += bs
            global_step += 1

            if step % 50 == 0:
                lr_dit, lr_schema = get_lrs(optimizer)
                print(
                    f"[TRAIN] epoch={epoch:03d} step={step:05d} "
                    f"loss={loss.item():.6f} "
                    f"diff={diff_loss.item():.6f} "
                    f"phys={phys.item():.6f} "
                    f"grad_before={float(grad_norm_before_clip):.6f} "
                    f"grad_after={float(grad_norm_after_clip):.6f} "
                    f"lr_dit={lr_dit:.2e} "
                    f"lr_schema={lr_schema:.2e}"
                )

        train_loss = train_loss_sum / max(train_count, 1)
        train_diff = train_diff_sum / max(train_count, 1)
        train_phys = train_phys_sum / max(train_count, 1)

        # -------------------------
        # validation
        # -------------------------
        dit.eval()
        schema_enc.eval()

        val_loss_sum = 0.0
        val_diff_sum = 0.0
        val_phys_sum = 0.0
        val_count = 0

        with torch.no_grad():
            for val_step, batch in enumerate(val_loader):
                step_info = f"[epoch={epoch:03d} val_step={val_step:05d}]"

                x = batch["x"].to(device, non_blocking=True)
                text = batch["text"]

                check_finite("val_x", x, step_info)

                mu, _ = vae.enc(x)
                mu = mu.float()
                check_finite("val_mu", mu, step_info)

                z0 = mu * LATENT_SCALE
                check_finite("val_z0", z0, step_info)

                B = z0.shape[0]
                t = torch.randint(0, diffusion.T, (B,), device=device)
                noise = torch.randn_like(z0)
                check_finite("val_noise", noise, step_info)

                zt = diffusion.q_sample(z0, t, noise)
                zt = zt.float()
                check_finite("val_zt", zt, step_info)

                text_feat, text_attn_mask = clip(text)
                text_feat = text_feat.float()
                check_finite("val_text_feat", text_feat, step_info)

                # text -> CIR validation: zero schema
                schema_zeros = torch.zeros(B, 49, device=device, dtype=torch.float32)
                schema_feat = schema_enc(schema_zeros).float()
                check_finite("val_schema_feat", schema_feat, step_info)

                pred_eps = dit(
                    z=zt,
                    t=t,
                    text_feat=text_feat,
                    schema_feat=schema_feat,
                    text_attn_mask=text_attn_mask,
                )
                pred_eps = pred_eps.float()
                check_finite("val_pred_eps", pred_eps, step_info)

                diff_loss = F.mse_loss(pred_eps, noise.float())
                check_finite("val_diff_loss", diff_loss, step_info)

                if lambda_phys > 0.0:
                    z0_pred = diffusion.predict_x0_from_eps(zt, t, pred_eps).float()
                    z0_pred = z0_pred.clamp(-5.0, 5.0)
                    x_pred = vae.dec(z0_pred / LATENT_SCALE).float()
                    phys = physics_loss(
                        x_pred,
                        amp_scale=amp_scale,
                        tau_log_mean=tau_log_mean,
                        tau_log_std=tau_log_std,
                    ).float()
                    check_finite("val_phys", phys, step_info)
                else:
                    phys = torch.zeros((), device=device, dtype=torch.float32)

                loss = diff_loss + lambda_phys * phys
                check_finite("val_loss_batch", loss, step_info)

                bs = x.size(0)
                val_loss_sum += loss.item() * bs
                val_diff_sum += diff_loss.item() * bs
                val_phys_sum += phys.item() * bs
                val_count += bs

                if val_step % 20 == 0:
                    print(
                        f"[VAL] epoch={epoch:03d} step={val_step:05d} "
                        f"loss={loss.item():.6f} "
                        f"diff={diff_loss.item():.6f} "
                        f"phys={phys.item():.6f}"
                    )

        val_loss = val_loss_sum / max(val_count, 1)
        val_diff = val_diff_sum / max(val_count, 1)
        val_phys = val_phys_sum / max(val_count, 1)

        lr_dit, lr_schema = get_lrs(optimizer)

        print(
            f"[DiT] epoch={epoch:03d} "
            f"train_loss={train_loss:.6f} "
            f"train_diff={train_diff:.6f} "
            f"train_phys={train_phys:.6f} "
            f"val_loss(text_only)={val_loss:.6f} "
            f"val_diff={val_diff:.6f} "
            f"val_phys={val_phys:.6f} "
            f"lr_dit={lr_dit:.2e} "
            f"lr_schema={lr_schema:.2e}"
        )

        append_csv(
            log_path,
            [
                epoch,
                train_loss,
                train_diff,
                train_phys,
                val_loss,
                val_diff,
                val_phys,
                lr_dit,
                lr_schema,
            ],
        )

        dit_to_save = unwrap_model(dit)
        schema_to_save = unwrap_model(schema_enc)

        dit_ckpt_obj = {
            "epoch": epoch,
            "global_step": global_step,
            "model": dit_to_save.state_dict(),
            "optimizer": optimizer.state_dict(),
            "amp_scale": amp_scale,
            "tau_log_mean": tau_log_mean,
            "tau_log_std": tau_log_std,
        }

        schema_ckpt_obj = {
            "epoch": epoch,
            "global_step": global_step,
            "model": schema_to_save.state_dict(),
            "optimizer": optimizer.state_dict(),
            "amp_scale": amp_scale,
            "tau_log_mean": tau_log_mean,
            "tau_log_std": tau_log_std,
        }

        torch.save(dit_ckpt_obj, os.path.join(ckpt_dir, "dit_last.pt"))
        torch.save(schema_ckpt_obj, os.path.join(ckpt_dir, "schema_enc_last.pt"))

        if math.isfinite(val_loss) and (val_loss < best_val):
            best_val = val_loss
            torch.save(dit_ckpt_obj, os.path.join(ckpt_dir, "dit.pt"))
            torch.save(schema_ckpt_obj, os.path.join(ckpt_dir, "schema_enc.pt"))
            print("  -> saved best diffusion checkpoints")

    print("Finished diffusion training.")
    print(f"History saved to: {log_path}")


if __name__ == "__main__":
    main()