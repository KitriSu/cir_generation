import os
import json
import random
import time
import torch
import numpy as np
import scipy.io as sio
from torch.utils.data import Dataset


TAU_EPS = 1e-12
TAU_PAD_NORM = -8.0
AMP_EPS = 1e-12


def pad_paths(x, max_paths=40, nsnap=500, pad_value=0.0):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2:
        raise ValueError(f"Expected 2D array [P,T], got shape={x.shape}")

    P, T = x.shape
    out = np.full((max_paths, nsnap), pad_value, dtype=np.float32)

    p_use = min(P, max_paths)
    t_use = min(T, nsnap)
    out[:p_use, :t_use] = x[:p_use, :t_use]
    return out, p_use, t_use


def pad_tau_edge(raw_tau, max_paths=40, nsnap=500):
    raw_tau = np.asarray(raw_tau, dtype=np.float32)
    if raw_tau.ndim != 2:
        raise ValueError(f"Expected 2D tau [P,T], got shape={raw_tau.shape}")

    P, T = raw_tau.shape
    out = np.zeros((max_paths, nsnap), dtype=np.float32)

    p_use = min(P, max_paths)
    t_use = min(T, nsnap)

    if p_use == 0 or t_use == 0:
        return out, p_use, t_use

    out[:p_use, :t_use] = raw_tau[:p_use, :t_use]

    if t_use < nsnap:
        out[:p_use, t_use:] = out[:p_use, t_use - 1:t_use]

    if p_use < max_paths:
        out[p_use:, :] = out[p_use - 1:p_use, :]

    return out, p_use, t_use


def safe_get(d, keys, default):
    cur = d
    for k in keys:
        if not isinstance(cur, dict) or k not in cur:
            return default
        cur = cur[k]
    return cur


def one_hot(value, choices):
    vec = np.zeros(len(choices), dtype=np.float32)
    if value in choices:
        vec[choices.index(value)] = 1.0
    return vec


class CIRDataset(Dataset):
    ENV_CHOICES = ["indoor", "highway", "rural", "suburban", "urban", "other"]
    CHANNEL_STATE_CHOICES = ["LOS", "NLOS", "auto", "unknown"]
    TX_ROLE_CHOICES = ["bs", "ap", "ue", "vehicle", "other"]
    RX_ROLE_CHOICES = ["bs", "ap", "ue", "vehicle", "other"]
    MOTION_TYPE_CHOICES = ["static", "linear", "other"]

    def __init__(
        self,
        captions_root,
        schema_root,
        cir_root,
        max_paths=40,
        nsnap=500,
        split="train",
        train_ratio=0.8,
        val_ratio=0.1,
        seed=42,
        scenario_filter=None,
        max_samples=None,
        verbose=True,
        norm_stats_path=None,
    ):
        if split not in ["train", "val", "test"]:
            raise ValueError(f"split must be one of ['train','val','test'], got {split}")

        if train_ratio <= 0 or val_ratio < 0 or train_ratio + val_ratio >= 1:
            raise ValueError("Require 0 < train_ratio, 0 <= val_ratio, and train_ratio + val_ratio < 1")

        self.captions_root = captions_root
        self.schema_root = schema_root
        self.cir_root = cir_root
        self.max_paths = max_paths
        self.nsnap = nsnap
        self.split = split
        self.verbose = verbose
        self.samples = []

        if norm_stats_path is None:
            norm_stats_path = os.path.join(cir_root, "_norm_stats.json")
        self.norm_stats_path = norm_stats_path

        rng = random.Random(seed)
        scenarios = sorted(os.listdir(cir_root))

        if scenario_filter is not None:
            if isinstance(scenario_filter, str):
                scenario_filter = {scenario_filter}
            else:
                scenario_filter = set(scenario_filter)
            scenarios = [s for s in scenarios if s in scenario_filter]

        skipped = 0
        split_stats = {}

        for scenario in scenarios:
            cir_dir = os.path.join(cir_root, scenario)
            schema_dir = os.path.join(schema_root, scenario)
            caption_dir = os.path.join(captions_root, scenario)

            if not os.path.isdir(cir_dir):
                continue
            if not os.path.isdir(schema_dir):
                if verbose:
                    print(f"[skip scenario] missing schema dir: {schema_dir}")
                continue
            if not os.path.isdir(caption_dir):
                if verbose:
                    print(f"[skip scenario] missing caption dir: {caption_dir}")
                continue

            mat_files = sorted([f for f in os.listdir(cir_dir) if f.endswith(".mat")])
            scenario_samples = []

            for fname in mat_files:
                base = fname[:-4]
                mat_path = os.path.join(cir_dir, fname)
                json_path = os.path.join(schema_dir, base + ".json")

                txt_path = os.path.join(caption_dir, base + ".txt")
                caption_json_path = os.path.join(caption_dir, base + ".json")

                caption_path = None
                if os.path.exists(txt_path):
                    caption_path = txt_path
                elif os.path.exists(caption_json_path):
                    caption_path = caption_json_path

                if not os.path.exists(json_path):
                    skipped += 1
                    continue
                if caption_path is None:
                    skipped += 1
                    continue

                scenario_samples.append({
                    "scenario": scenario,
                    "mat": mat_path,
                    "json": json_path,
                    "caption": caption_path,
                })

            if len(scenario_samples) == 0:
                continue

            rng.shuffle(scenario_samples)

            n = len(scenario_samples)
            n_train = int(n * train_ratio)
            n_val = int(n * val_ratio)

            if n >= 3:
                if n_train == 0:
                    n_train = 1
                if n_val == 0:
                    n_val = 1
                if n_train + n_val >= n:
                    n_val = max(1, n - n_train - 1)

            train_samples = scenario_samples[:n_train]
            val_samples = scenario_samples[n_train:n_train + n_val]
            test_samples = scenario_samples[n_train + n_val:]

            split_stats[scenario] = {
                "total": n,
                "train": len(train_samples),
                "val": len(val_samples),
                "test": len(test_samples),
            }

            if split == "train":
                chosen = train_samples
            elif split == "val":
                chosen = val_samples
            else:
                chosen = test_samples

            self.samples.extend(chosen)

            if max_samples is not None and len(self.samples) >= max_samples:
                self.samples = self.samples[:max_samples]
                break

        if len(self.samples) == 0:
            raise RuntimeError(f"No valid samples found for split='{split}'. Check paths or split ratios.")

        self._build_or_load_norm_stats()

        if verbose:
            print(f"CIRDataset loaded: split={split}, samples={len(self.samples)}, skipped={skipped}")
            for sc, st in split_stats.items():
                print(f"  {sc}: total={st['total']} train={st['train']} val={st['val']} test={st['test']}")
            print(
                f"[norm stats] amp_scale={self.amp_scale:.6e}, "
                f"tau_log_mean={self.tau_log_mean:.6f}, "
                f"tau_log_std={self.tau_log_std:.6f}"
            )
            print(f"[norm stats] path={self.norm_stats_path}")

    def _build_or_load_norm_stats(self):
        if os.path.exists(self.norm_stats_path):
            with open(self.norm_stats_path, "r", encoding="utf-8") as f:
                stats = json.load(f)

            self.amp_scale = float(stats["amp_scale"])
            self.tau_log_mean = float(stats["tau_log_mean"])
            self.tau_log_std = float(stats["tau_log_std"])
            self.tau_min = float(stats["tau_min"])
            self.tau_max = float(stats["tau_max"])
            return

        if self.split != "train":
            raise RuntimeError(
                f"Norm stats file not found: {self.norm_stats_path}. "
                "Create the train dataset first so stats can be built."
            )

        print("[norm stats] computing memory-safe streaming stats...")

        amp_max = 0.0

        tau_count = 0
        tau_sum = 0.0
        tau_sq_sum = 0.0
        tau_min = float("inf")
        tau_max = 0.0

        for i, s in enumerate(self.samples):
            if i % 500 == 0:
                print(f"[norm stats] scanned {i}/{len(self.samples)}")

            try:
                mat = sio.loadmat(s["mat"])
            except Exception as e:
                print(f"[norm stats] skip bad mat: {s['mat']} err={repr(e)}")
                continue

            if "a_re" not in mat or "a_im" not in mat or "tau" not in mat:
                continue

            a_re = np.asarray(mat["a_re"], dtype=np.float32)
            a_im = np.asarray(mat["a_im"], dtype=np.float32)
            tau = np.asarray(mat["tau"], dtype=np.float32)

            # shared amplitude scale for both real and imag
            if np.isfinite(a_re).any():
                amp_max = max(amp_max, float(np.max(np.abs(a_re[np.isfinite(a_re)]))))
            if np.isfinite(a_im).any():
                amp_max = max(amp_max, float(np.max(np.abs(a_im[np.isfinite(a_im)]))))

            # streaming tau log stats
            valid = np.isfinite(tau) & (tau > 0)
            if np.any(valid):
                tau_valid = tau[valid]
                tau_min = min(tau_min, float(np.min(tau_valid)))
                tau_max = max(tau_max, float(np.max(tau_valid)))

                tau_log = np.log10(np.clip(tau_valid, TAU_EPS, None))

                tau_count += tau_log.size
                tau_sum += float(np.sum(tau_log))
                tau_sq_sum += float(np.sum(tau_log ** 2))

        if tau_count == 0:
            raise RuntimeError("Could not build normalization stats from training split.")

        tau_log_mean = tau_sum / tau_count
        tau_log_var = tau_sq_sum / tau_count - tau_log_mean ** 2
        tau_log_std = max(np.sqrt(max(tau_log_var, 1e-12)), 1e-6)

        amp_scale = max(amp_max, 1e-6)

        stats = {
            "amp_scale": amp_scale,
            "tau_log_mean": float(tau_log_mean),
            "tau_log_std": float(tau_log_std),
            "tau_min": tau_min,
            "tau_max": tau_max,
            "tau_eps": TAU_EPS,
            "tau_pad_norm": TAU_PAD_NORM,
        }

        os.makedirs(os.path.dirname(self.norm_stats_path), exist_ok=True)
        with open(self.norm_stats_path, "w", encoding="utf-8") as f:
            json.dump(stats, f, indent=2)

        self.amp_scale = amp_scale
        self.tau_log_mean = tau_log_mean
        self.tau_log_std = tau_log_std
        self.tau_min = tau_min
        self.tau_max = tau_max

        print("[norm stats] done.")

    def normalize_amp(self, x):
        return np.asarray(x, dtype=np.float32) / self.amp_scale

    def denormalize_amp(self, x_norm):
        return np.asarray(x_norm, dtype=np.float32) * self.amp_scale

    def normalize_tau_global(self, tau_padded):
        tau_padded = np.asarray(tau_padded, dtype=np.float32)
        out = np.full_like(tau_padded, fill_value=TAU_PAD_NORM, dtype=np.float32)

        valid = np.isfinite(tau_padded) & (tau_padded > 0)
        if np.any(valid):
            tau_log = np.log10(np.clip(tau_padded[valid], TAU_EPS, None))
            out[valid] = (tau_log - self.tau_log_mean) / self.tau_log_std

        return out

    def denormalize_tau_global(self, tau_norm):
        tau_log = tau_norm * self.tau_log_std + self.tau_log_mean
        tau = np.power(10.0, tau_log).astype(np.float32)
        tau = np.maximum(tau, 0.0)
        return tau

    def __len__(self):
        return len(self.samples)

    def _load_caption(self, path):
        if path.endswith(".txt"):
            with open(path, "r", encoding="utf-8") as f:
                return f.read().strip()

        if path.endswith(".json"):
            with open(path, "r", encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, dict):
                for k in ["caption", "text", "description"]:
                    if k in obj:
                        return str(obj[k]).strip()
            return str(obj).strip()

        raise ValueError(f"Unsupported caption format: {path}")

    def _load_mat(self, path):
        try:
            t0 = time.time()
            mat = sio.loadmat(path)
            dt = time.time() - t0
            if self.verbose and dt > 2.0:
                print(f"[slow loadmat] {dt:.2f}s  {path}")
        except Exception as e:
            raise RuntimeError(f"loadmat failed: {path} | err={repr(e)}")

        if "a_re" not in mat or "a_im" not in mat or "tau" not in mat:
            raise KeyError(f"Missing one of a_re/a_im/tau in {path}")

        a_re_raw, _, _ = pad_paths(mat["a_re"], self.max_paths, self.nsnap, pad_value=0.0)
        a_im_raw, _, _ = pad_paths(mat["a_im"], self.max_paths, self.nsnap, pad_value=0.0)
        tau_raw, _, _ = pad_tau_edge(mat["tau"], self.max_paths, self.nsnap)

        a_re = self.normalize_amp(a_re_raw)
        a_im = self.normalize_amp(a_im_raw)
        tau = self.normalize_tau_global(tau_raw)

        x = np.stack([a_re, a_im, tau], axis=0).astype(np.float32)
        return x

    def encode_schema(self, s):
        feats = []

        fc_hz = float(s.get("fc_hz", 0.0))
        feats.append(fc_hz / 1e10)

        speed_mps = float(safe_get(s, ["motion", "speed_mps"], 0.0))
        feats.append(speed_mps / 100.0)

        duration_s = float(safe_get(s, ["motion", "duration_s"], 0.0))
        feats.append(duration_s / 10.0)

        fps_hz = float(safe_get(s, ["motion", "fps_hz"], 0.0))
        feats.append(fps_hz / 1000.0)

        delta_t_s = float(safe_get(s, ["motion", "delta_t_s"], 0.0))
        feats.append(delta_t_s / 0.1)

        track_length_m = float(safe_get(s, ["motion", "track_length_m"], 0.0))
        feats.append(track_length_m / 1000.0)

        snapshots = float(safe_get(s, ["motion", "snapshots"], 0.0))
        feats.append(snapshots / 1000.0)

        is_static = float(bool(safe_get(s, ["motion", "is_static"], False)))
        feats.append(is_static)

        initial_distance_m = float(safe_get(s, ["geometry", "initial_distance_m"], 0.0))
        feats.append(initial_distance_m / 1000.0)

        tx_xyz = safe_get(s, ["geometry", "tx_xyz_m"], [0.0, 0.0, 0.0])
        tx_x, tx_y, tx_z = [float(v) for v in tx_xyz]
        feats.extend([tx_x / 1000.0, tx_y / 1000.0, tx_z / 100.0])

        rx_xyz = safe_get(s, ["geometry", "rx0_xyz_m"], [0.0, 0.0, 0.0])
        rx_x, rx_y, rx_z = [float(v) for v in rx_xyz]
        feats.extend([rx_x / 1000.0, rx_y / 1000.0, rx_z / 100.0])

        env = s.get("env", "other")
        feats.extend(one_hot(env, self.ENV_CHOICES))

        channel_state = s.get("channel_state", "unknown")
        feats.extend(one_hot(channel_state, self.CHANNEL_STATE_CHOICES))

        tx_role = safe_get(s, ["link", "tx_role"], "other")
        if tx_role not in self.TX_ROLE_CHOICES:
            tx_role = "other"
        feats.extend(one_hot(tx_role, self.TX_ROLE_CHOICES))

        rx_role = safe_get(s, ["link", "rx_role"], "other")
        if rx_role not in self.RX_ROLE_CHOICES:
            rx_role = "other"
        feats.extend(one_hot(rx_role, self.RX_ROLE_CHOICES))

        motion_type = safe_get(s, ["motion", "type"], "other")
        if motion_type not in self.MOTION_TYPE_CHOICES:
            motion_type = "other"
        feats.extend(one_hot(motion_type, self.MOTION_TYPE_CHOICES))

        scenario = str(s.get("scenario", "")).lower()
        feats.append(1.0 if "highway" in scenario else 0.0)
        feats.append(1.0 if "indoor" in scenario or "inf" in scenario else 0.0)
        feats.append(1.0 if "rural" in scenario or "rma" in scenario else 0.0)
        feats.append(1.0 if "suburban" in scenario else 0.0)
        feats.append(1.0 if "urban" in scenario or "uma" in scenario or "umi" in scenario else 0.0)
        feats.append(1.0 if "los" in scenario and "nlos" not in scenario else 0.0)
        feats.append(1.0 if "nlos" in scenario else 0.0)
        feats.append(1.0 if "37.885" in scenario else 0.0)
        feats.append(1.0 if "uma" in scenario else 0.0)
        feats.append(1.0 if "umi" in scenario else 0.0)
        feats.append(1.0 if "rma" in scenario else 0.0)

        return np.array(feats, dtype=np.float32)

    def __getitem__(self, idx):
        sample = self.samples[idx]

        try:
            x = self._load_mat(sample["mat"])
            caption = self._load_caption(sample["caption"])

            with open(sample["json"], "r", encoding="utf-8") as f:
                schema = json.load(f)

            schema_vec = self.encode_schema(schema)

            return {
                "x": torch.tensor(x, dtype=torch.float32),
                "text": caption,
                "schema": torch.tensor(schema_vec, dtype=torch.float32),
                "scenario": sample["scenario"],
                "mat_path": sample["mat"],
                "schema_path": sample["json"],
                "caption_path": sample["caption"],
            }

        except Exception as e:
            print(f"[dataset error] idx={idx}")
            print(f"  mat={sample['mat']}")
            print(f"  json={sample['json']}")
            print(f"  caption={sample['caption']}")
            print(f"  err={repr(e)}")
            raise