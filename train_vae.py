import os
import time
import csv
import shutil
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset import CIRDataset
from models.vae import VAE, vae_loss


def get_kl_weight(epoch, warmup_epochs=20, max_kl=1e-4):
    if epoch >= warmup_epochs:
        return max_kl
    return max_kl * (epoch + 1) / warmup_epochs


def atomic_torch_save(obj, save_path):
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    tmp_path = save_path + ".tmp"
    torch.save(obj, tmp_path)
    os.replace(tmp_path, save_path)


def append_history_row(csv_path, row_dict):
    file_exists = os.path.isfile(csv_path)
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "epoch",
                "kl_weight",
                "train_loss",
                "val_loss",
                "val_complex",
                "val_tau",
                "val_power",
                "val_path",
                "val_kl",
                "epoch_time_sec",
                "elapsed_min",
                "amp_scale",
                "tau_log_mean",
                "tau_log_std",
            ],
        )
        if not file_exists:
            writer.writeheader()
        writer.writerow(row_dict)


def load_history_best(csv_path):
    if not os.path.isfile(csv_path):
        return float("inf")

    best_val = float("inf")
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                v = float(row["val_loss"])
                if v < best_val:
                    best_val = v
            except Exception:
                pass
    return best_val


def check_disk_space(path, min_free_gb=20):
    total, used, free = shutil.disk_usage(path)
    free_gb = free / (1024 ** 3)
    print(f"[disk] free space at {path}: {free_gb:.2f} GB")
    if free_gb < min_free_gb:
        raise RuntimeError(
            f"Low disk space at {path}: only {free_gb:.2f} GB left, "
            f"which is below min_free_gb={min_free_gb}"
        )


def quick_dataset_check(ds, max_check=None):
    n = len(ds) if max_check is None else min(len(ds), max_check)
    print(f"[check] scanning {n} samples from split={ds.split}")
    bad = []

    for i in range(n):
        try:
            sample = ds[i]
            x = sample["x"]
            if not torch.isfinite(x).all():
                raise RuntimeError("non-finite values found in x")
        except Exception as e:
            sample_meta = ds.samples[i] if hasattr(ds, "samples") else {"mat": "unknown"}
            bad.append((i, sample_meta.get("mat", "unknown"), repr(e)))
            print(f"[bad] idx={i} mat={sample_meta.get('mat', 'unknown')} err={repr(e)}")

    print(f"[check] done. bad={len(bad)} / {n}")
    return bad


def tensor_stats(name, t):
    if t is None:
        return f"{name}: None"
    with torch.no_grad():
        t_det = t.detach()
        finite_mask = torch.isfinite(t_det)
        finite_ratio = finite_mask.float().mean().item()
        if finite_mask.any():
            tf = t_det[finite_mask]
            return (
                f"{name}: shape={tuple(t_det.shape)}, "
                f"finite_ratio={finite_ratio:.6f}, "
                f"min={tf.min().item():.4e}, "
                f"max={tf.max().item():.4e}, "
                f"mean={tf.mean().item():.4e}, "
                f"std={tf.std().item():.4e}"
            )
        else:
            return (
                f"{name}: shape={tuple(t_det.shape)}, "
                f"finite_ratio={finite_ratio:.6f}, no finite values"
            )


def maybe_get_sample_ids(batch):
    info = {}
    for k in ["idx", "mat", "caption_path", "schema_path", "cir_path"]:
        if k in batch:
            info[k] = batch[k]
    return info


def print_batch_debug(prefix, batch_idx, batch, x, x_hat=None, mu=None, logvar=None, loss=None):
    print(f"\n[debug] {prefix} batch={batch_idx}")
    sample_info = maybe_get_sample_ids(batch)
    if sample_info:
        print(f"[debug] sample_info={sample_info}")

    try:
        print("[debug]", tensor_stats("x", x))
    except Exception as e:
        print(f"[debug] failed x stats: {repr(e)}")

    try:
        if x_hat is not None:
            print("[debug]", tensor_stats("x_hat", x_hat))
    except Exception as e:
        print(f"[debug] failed x_hat stats: {repr(e)}")

    try:
        if mu is not None:
            print("[debug]", tensor_stats("mu", mu))
    except Exception as e:
        print(f"[debug] failed mu stats: {repr(e)}")

    try:
        if logvar is not None:
            print("[debug]", tensor_stats("logvar", logvar))
    except Exception as e:
        print(f"[debug] failed logvar stats: {repr(e)}")

    try:
        if loss is not None:
            print(f"[debug] loss={loss.detach().item() if torch.is_tensor(loss) else loss}")
    except Exception as e:
        print(f"[debug] failed loss print: {repr(e)}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    captions_root = os.path.join(base_dir, "../captions")
    schema_root = os.path.join(base_dir, "../quadriga_dataset")
    cir_root = os.path.join(base_dir, "../quadriga_dataset_windowed")

    ckpt_dir = "/mnt/nas/yuqingsu/cir_checkpoints"
    os.makedirs(ckpt_dir, exist_ok=True)
    history_csv = os.path.join(ckpt_dir, "vae_history.csv")

    # -------------------------
    # training config
    # -------------------------
    resume = True
    resume_ckpt = os.path.join(ckpt_dir, "vae_last.pt")
    start_epoch = 0
    num_epochs = 100

    batch_size_train = 4
    batch_size_val = 8
    num_workers = 4
    lr = 1e-4
    grad_clip = 1.0

    # stability
    logvar_min = -20.0
    logvar_max = 20.0
    skip_bad_batches = True
    debug_on_bad_batch = True

    if torch.cuda.is_available():
        device = "cuda:0"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    print("Using device:", device)
    if torch.cuda.is_available():
        print("GPU name:", torch.cuda.get_device_name(0))

    check_disk_space(ckpt_dir, min_free_gb=20)

    print("[stage] building train dataset...")
    train_ds = CIRDataset(
        captions_root=captions_root,
        schema_root=schema_root,
        cir_root=cir_root,
        split="train",
        seed=42,
        verbose=True,
    )
    print(f"[stage] train dataset built: {len(train_ds)}")

    print("[stage] building val dataset...")
    val_ds = CIRDataset(
        captions_root=captions_root,
        schema_root=schema_root,
        cir_root=cir_root,
        split="val",
        seed=42,
        verbose=True,
    )
    print(f"[stage] val dataset built: {len(val_ds)}")

    print(
        f"[norm] amp_scale={train_ds.amp_scale:.6e}, "
        f"tau_log_mean={train_ds.tau_log_mean:.6f}, "
        f"tau_log_std={train_ds.tau_log_std:.6f}"
    )

    # optional stronger data sanity check
    # quick_dataset_check(train_ds, max_check=2000)
    # quick_dataset_check(val_ds, max_check=200)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size_train,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device.startswith("cuda")),
        drop_last=False,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size_val,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.startswith("cuda")),
        drop_last=False,
    )

    model = VAE(in_ch=3, latent_ch=8).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    best_val = load_history_best(history_csv) if resume else float("inf")

    if resume:
        if not os.path.isfile(resume_ckpt):
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_ckpt}")

        print(f"Resuming model weights from: {resume_ckpt}")
        state = torch.load(resume_ckpt, map_location=device)

        if isinstance(state, dict) and "model" in state:
            model.load_state_dict(state["model"])
            if "optimizer" in state:
                optimizer.load_state_dict(state["optimizer"])
            start_epoch = int(state.get("epoch", -1)) + 1
        else:
            model.load_state_dict(state)

        print(f"Resume start epoch: {start_epoch}")
        print(f"Previous best val from history: {best_val:.6f}")
    else:
        print("Training from scratch.")

    total_start = time.time()

    for epoch in range(start_epoch, num_epochs):
        epoch_start = time.time()
        kl_weight = get_kl_weight(epoch, warmup_epochs=20, max_kl=1e-4)

        # -------------------------
        # train
        # -------------------------
        model.train()
        train_sum = 0.0
        train_count = 0
        skipped_train_batches = 0

        train_pbar = tqdm(
            train_loader,
            desc=f"Epoch {epoch:03d} [train]",
            leave=False,
            dynamic_ncols=True,
        )

        for batch_idx, batch in enumerate(train_pbar):
            x_hat = None
            mu = None
            logvar = None
            loss = None

            try:
                x = batch["x"].to(device)

                if not torch.isfinite(x).all():
                    if debug_on_bad_batch:
                        print_batch_debug("non-finite input", batch_idx, batch, x)
                    if skip_bad_batches:
                        skipped_train_batches += 1
                        print(f"[warn] skipping train batch {batch_idx} due to non-finite x")
                        continue
                    raise RuntimeError(f"non-finite x at train batch {batch_idx}")

                x_hat, mu, logvar, z = model(x)

                if not torch.isfinite(x_hat).all():
                    if debug_on_bad_batch:
                        print_batch_debug("non-finite x_hat", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar)
                    if skip_bad_batches:
                        skipped_train_batches += 1
                        print(f"[warn] skipping train batch {batch_idx} due to non-finite x_hat")
                        continue
                    raise RuntimeError(f"non-finite x_hat at train batch {batch_idx}")

                if not torch.isfinite(mu).all():
                    if debug_on_bad_batch:
                        print_batch_debug("non-finite mu", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar)
                    if skip_bad_batches:
                        skipped_train_batches += 1
                        print(f"[warn] skipping train batch {batch_idx} due to non-finite mu")
                        continue
                    raise RuntimeError(f"non-finite mu at train batch {batch_idx}")

                if not torch.isfinite(logvar).all():
                    if debug_on_bad_batch:
                        print_batch_debug("non-finite logvar", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar)
                    if skip_bad_batches:
                        skipped_train_batches += 1
                        print(f"[warn] skipping train batch {batch_idx} due to non-finite logvar")
                        continue
                    raise RuntimeError(f"non-finite logvar at train batch {batch_idx}")

                logvar = torch.clamp(logvar, min=logvar_min, max=logvar_max)

                loss, stats = vae_loss(x, x_hat, mu, logvar, kl_weight=kl_weight)

                if not torch.isfinite(loss):
                    if debug_on_bad_batch:
                        print_batch_debug("non-finite loss", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar, loss=loss)
                        print(f"[debug] stats={stats}")
                    if skip_bad_batches:
                        skipped_train_batches += 1
                        print(f"[warn] skipping train batch {batch_idx} due to non-finite loss")
                        continue
                    raise RuntimeError(f"non-finite loss at train batch {batch_idx}")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)

                if isinstance(grad_norm, torch.Tensor):
                    grad_norm_value = grad_norm.item()
                else:
                    grad_norm_value = float(grad_norm)

                if not torch.isfinite(torch.tensor(grad_norm_value)):
                    if debug_on_bad_batch:
                        print_batch_debug("non-finite grad norm", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar, loss=loss)
                        print(f"[debug] grad_norm={grad_norm_value}")
                    optimizer.zero_grad(set_to_none=True)
                    if skip_bad_batches:
                        skipped_train_batches += 1
                        print(f"[warn] skipping optimizer step at batch {batch_idx} due to non-finite grad_norm")
                        continue
                    raise RuntimeError(f"non-finite grad norm at train batch {batch_idx}")

                optimizer.step()

                bs = x.size(0)
                train_sum += loss.item() * bs
                train_count += bs

                train_pbar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "klw": f"{kl_weight:.1e}",
                    "b": batch_idx,
                    "skip": skipped_train_batches,
                })

            except Exception as e:
                print(f"[warn] exception at train batch {batch_idx}: {repr(e)}")
                if skip_bad_batches:
                    skipped_train_batches += 1
                    optimizer.zero_grad(set_to_none=True)
                    continue
                raise

        train_loss = train_sum / max(train_count, 1)

        # -------------------------
        # val
        # -------------------------
        model.eval()
        val_sum = 0.0
        val_count = 0
        val_complex = 0.0
        val_tau = 0.0
        val_power = 0.0
        val_path = 0.0
        val_kl = 0.0
        skipped_val_batches = 0

        val_pbar = tqdm(
            val_loader,
            desc=f"Epoch {epoch:03d} [val]",
            leave=False,
            dynamic_ncols=True,
        )

        with torch.no_grad():
            for batch_idx, batch in enumerate(val_pbar):
                x_hat = None
                mu = None
                logvar = None
                loss = None

                try:
                    x = batch["x"].to(device)

                    if not torch.isfinite(x).all():
                        if debug_on_bad_batch:
                            print_batch_debug("val non-finite input", batch_idx, batch, x)
                        skipped_val_batches += 1
                        print(f"[warn] skipping val batch {batch_idx} due to non-finite x")
                        continue

                    x_hat, mu, logvar, z = model(x)

                    if not torch.isfinite(x_hat).all():
                        if debug_on_bad_batch:
                            print_batch_debug("val non-finite x_hat", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar)
                        skipped_val_batches += 1
                        print(f"[warn] skipping val batch {batch_idx} due to non-finite x_hat")
                        continue

                    if not torch.isfinite(mu).all():
                        if debug_on_bad_batch:
                            print_batch_debug("val non-finite mu", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar)
                        skipped_val_batches += 1
                        print(f"[warn] skipping val batch {batch_idx} due to non-finite mu")
                        continue

                    if not torch.isfinite(logvar).all():
                        if debug_on_bad_batch:
                            print_batch_debug("val non-finite logvar", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar)
                        skipped_val_batches += 1
                        print(f"[warn] skipping val batch {batch_idx} due to non-finite logvar")
                        continue

                    logvar = torch.clamp(logvar, min=logvar_min, max=logvar_max)

                    loss, stats = vae_loss(x, x_hat, mu, logvar, kl_weight=kl_weight)

                    if not torch.isfinite(loss):
                        if debug_on_bad_batch:
                            print_batch_debug("val non-finite loss", batch_idx, batch, x, x_hat=x_hat, mu=mu, logvar=logvar, loss=loss)
                            print(f"[debug] val stats={stats}")
                        skipped_val_batches += 1
                        print(f"[warn] skipping val batch {batch_idx} due to non-finite loss")
                        continue

                    bs = x.size(0)
                    val_sum += loss.item() * bs
                    val_complex += stats["loss_complex"] * bs
                    val_tau += stats["loss_tau"] * bs
                    val_power += stats["loss_power"] * bs
                    val_path += stats["loss_path"] * bs
                    val_kl += stats["loss_kl"] * bs
                    val_count += bs

                    val_pbar.set_postfix({
                        "loss": f"{loss.item():.4f}",
                        "skip": skipped_val_batches,
                    })

                except Exception as e:
                    skipped_val_batches += 1
                    print(f"[warn] exception at val batch {batch_idx}: {repr(e)}")
                    continue

        val_loss = val_sum / max(val_count, 1)
        val_complex /= max(val_count, 1)
        val_tau /= max(val_count, 1)
        val_power /= max(val_count, 1)
        val_path /= max(val_count, 1)
        val_kl /= max(val_count, 1)

        epoch_time = time.time() - epoch_start
        elapsed_min = (time.time() - total_start) / 60.0
        remaining_epochs = num_epochs - epoch - 1
        eta_total_sec = remaining_epochs * epoch_time

        print(
            f"[VAE] epoch={epoch:03d} "
            f"klw={kl_weight:.6e} "
            f"train={train_loss:.6f} "
            f"val={val_loss:.6f} "
            f"(complex={val_complex:.6f}, tau={val_tau:.6f}, "
            f"power={val_power:.6f}, path={val_path:.6f}, kl={val_kl:.6f})"
        )
        print(
            f"      epoch_time={epoch_time:.1f}s "
            f"| elapsed={elapsed_min:.1f}min "
            f"| eta={eta_total_sec/60:.1f}min "
            f"| skipped_train={skipped_train_batches} "
            f"| skipped_val={skipped_val_batches}"
        )

        ckpt_obj = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "amp_scale": train_ds.amp_scale,
            "tau_log_mean": train_ds.tau_log_mean,
            "tau_log_std": train_ds.tau_log_std,
        }

        atomic_torch_save(ckpt_obj, os.path.join(ckpt_dir, "vae_last.pt"))
        atomic_torch_save(ckpt_obj, os.path.join(ckpt_dir, f"vae_epoch_{epoch:03d}.pt"))

        if val_count > 0 and val_loss < best_val:
            best_val = val_loss
            atomic_torch_save(ckpt_obj, os.path.join(ckpt_dir, "vae.pt"))
            print("  -> saved best VAE checkpoint")

        append_history_row(
            history_csv,
            {
                "epoch": epoch,
                "kl_weight": kl_weight,
                "train_loss": train_loss,
                "val_loss": val_loss,
                "val_complex": val_complex,
                "val_tau": val_tau,
                "val_power": val_power,
                "val_path": val_path,
                "val_kl": val_kl,
                "epoch_time_sec": epoch_time,
                "elapsed_min": elapsed_min,
                "amp_scale": train_ds.amp_scale,
                "tau_log_mean": train_ds.tau_log_mean,
                "tau_log_std": train_ds.tau_log_std,
            },
        )

    print("Finished VAE training.")


if __name__ == "__main__":
    main()