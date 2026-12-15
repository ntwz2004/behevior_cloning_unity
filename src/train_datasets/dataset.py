import os
import re
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

LABEL_TO_IDX = {"forward": 0, "left": 1, "right": 2}
IDX_TO_LABEL = {0: "forward", 1: "left", 2: "right"}
FLIP_LABEL = {0: 0, 1: 2, 2: 1}  # forward->forward, left<->right
TIMESTAMP_RE = re.compile(r"_(\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)

# ใช้ช่วง Visual DR ชุดเดียวกับ unity_env.py (B1 / RQ2)
VISUAL_DR_PRESETS = {
    "narrow": {
        "contrast": (0.85, 1.15),
        "brightness": (-15.0, 15.0),
        "channel_gain": (0.92, 1.08),
        "hue_shift": (-5, 5),
        "sat_scale": (0.85, 1.15),
        "noise_std": (2.0, 5.0),
        "noise_prob": 0.40,
        "blur_prob": 0.20,
        "shadow_prob": 0.30,
        "shadow_darkness": (0.65, 0.90),
        "glare_prob": 0.20,
        "glare_intensity": (15.0, 40.0),
    },
    "medium": {
        "contrast": (0.75, 1.30),
        "brightness": (-35.0, 35.0),
        "channel_gain": (0.85, 1.15),
        "hue_shift": (-10, 10),
        "sat_scale": (0.70, 1.35),
        "noise_std": (2.0, 10.0),
        "noise_prob": 0.70,
        "blur_prob": 0.35,
        "shadow_prob": 0.50,
        "shadow_darkness": (0.45, 0.80),
        "glare_prob": 0.40,
        "glare_intensity": (25.0, 70.0),
    },
    "wide": {
        "contrast": (0.60, 1.45),
        "brightness": (-55.0, 55.0),
        "channel_gain": (0.75, 1.25),
        "hue_shift": (-18, 18),
        "sat_scale": (0.55, 1.55),
        "noise_std": (5.0, 18.0),
        "noise_prob": 0.85,
        "blur_prob": 0.50,
        "shadow_prob": 0.70,
        "shadow_darkness": (0.30, 0.70),
        "glare_prob": 0.60,
        "glare_intensity": (40.0, 110.0),
    },
}


def apply_visual_dr_bgr(img_bgr_u8, cfg, rng):
    """สุ่มสภาพแสง สี เงา แสงสะท้อนพื้น noise และ blur บนภาพ BGR uint8 (ใช้เฉพาะชุด Train)"""
    h_img, w_img = img_bgr_u8.shape[:2]

    hsv = cv2.cvtColor(img_bgr_u8, cv2.COLOR_BGR2HSV)
    hue_shift = int(rng.integers(cfg["hue_shift"][0], cfg["hue_shift"][1] + 1))
    sat_scale = float(rng.uniform(*cfg["sat_scale"]))
    hsv[:, :, 0] = ((hsv[:, :, 0].astype(np.int16) + hue_shift) % 180).astype(np.uint8)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1].astype(np.float32) * sat_scale, 0, 255).astype(np.uint8)
    img = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR).astype(np.float32)

    contrast = float(rng.uniform(*cfg["contrast"]))
    brightness = float(rng.uniform(*cfg["brightness"]))
    ch_gain = rng.uniform(*cfg["channel_gain"], size=(1, 1, 3)).astype(np.float32)
    img = ((img - 127.5) * contrast + 127.5 + brightness) * ch_gain

    if rng.random() < cfg["shadow_prob"] or rng.random() < cfg["glare_prob"]:
        yy, xx = np.mgrid[0:h_img, 0:w_img]
        if rng.random() < cfg["shadow_prob"]:
            x1, y1 = rng.uniform(0, w_img), rng.uniform(0, h_img)
            angle = rng.uniform(0, 2.0 * np.pi)
            side = (xx - x1) * np.cos(angle) + (yy - y1) * np.sin(angle)
            darkness = float(rng.uniform(*cfg["shadow_darkness"]))
            blend = np.clip(side / 10.0 + 0.5, 0.0, 1.0)
            shadow_mask = (darkness + (1.0 - darkness) * blend).astype(np.float32)[..., None]
            img = img * shadow_mask

        if rng.random() < cfg["glare_prob"]:
            gx = rng.uniform(w_img * 0.1, w_img * 0.9)
            gy = rng.uniform(h_img * 0.25, h_img * 0.95)
            sx = rng.uniform(8.0, 28.0)
            sy = rng.uniform(6.0, 22.0)
            intensity = float(rng.uniform(*cfg["glare_intensity"]))
            gauss = np.exp(-(((xx - gx) ** 2) / (2.0 * sx ** 2) + ((yy - gy) ** 2) / (2.0 * sy ** 2)))
            img = img + (intensity * gauss).astype(np.float32)[..., None]

    if rng.random() < cfg["noise_prob"]:
        noise_std = float(rng.uniform(*cfg["noise_std"]))
        img = img + rng.normal(0.0, noise_std, size=img.shape).astype(np.float32)

    img = np.clip(img, 0, 255).astype(np.uint8)

    if rng.random() < cfg["blur_prob"]:
        img = cv2.GaussianBlur(img, (3, 3), 0)

    return img


class AutoDriveDataset(Dataset):
    """
    เก็บภาพดิบแบบ uint8 (H, W, 3) เพียงชุดเดียวในหน่วยความจำ แล้วอ้างอิงผ่าน index สำหรับการ balance
    ช่วยลดการใช้ RAM ลง ~15-20 เท่า ไม่คัดลอก array ภาพซ้ำ ทำให้เทรนบนโน้ตบุ๊กได้เร็วมาก
    """

    def __init__(self, images_u8, sample_specs, visual_dr_level="none", seed=42):
        # sample_specs: array shape (N, 3) -> (img_idx, do_flip, label)
        specs = np.asarray(sample_specs, dtype=np.int64)
        self.img_indices = specs[:, 0]
        self.do_flips = specs[:, 1]
        self.y = torch.from_numpy(np.ascontiguousarray(specs[:, 2], dtype=np.int64))

        self.visual_dr_level = str(visual_dr_level).lower()
        if self.visual_dr_level != "none":
            if self.visual_dr_level not in VISUAL_DR_PRESETS:
                raise ValueError(f"Invalid visual_dr_level={visual_dr_level!r}")
            self.images_u8 = np.ascontiguousarray(images_u8, dtype=np.uint8)
            self._dr_cfg = VISUAL_DR_PRESETS[self.visual_dr_level]
            self._rng = np.random.default_rng(seed)
            self._images_chw_u8 = None
        else:
            self.images_u8 = None
            self._dr_cfg = None
            self._rng = None
            # Pre-transpose เป็น (N, 3, H, W) uint8 ครั้งเดียว (เก็บชุดเดียวใน RAM ไม่ต้อง transpose/copy ทุกรอบ)
            self._images_chw_u8 = torch.from_numpy(
                np.ascontiguousarray(np.asarray(images_u8, dtype=np.uint8).transpose((0, 3, 1, 2)))
            )

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        img_i = self.img_indices[idx]
        if self._dr_cfg is None:
            t = self._images_chw_u8[img_i]
            if self.do_flips[idx]:
                t = torch.flip(t, dims=[2])
            return t.to(torch.float32).mul_(1.0 / 255.0), self.y[idx]

        img = self.images_u8[img_i]
        if self.do_flips[idx]:
            img = cv2.flip(img, 1)
        img = apply_visual_dr_bgr(img, self._dr_cfg, self._rng)
        tensor = torch.from_numpy(img.transpose((2, 0, 1)).copy()).to(torch.float32).mul_(1.0 / 255.0)
        return tensor, self.y[idx]


def _parse_label(filename):
    """ดึง label จากชื่อไฟล์ (เช่น left_1786428593300.jpg -> 1) ป้องกันการจับคำผิด"""
    lower = filename.lower()
    prefix = lower.split("_", 1)[0]
    if prefix in LABEL_TO_IDX:
        return LABEL_TO_IDX[prefix]
    for name, idx in LABEL_TO_IDX.items():
        if name in lower:
            return idx
    return None


def _parse_timestamp(filename):
    match = TIMESTAMP_RE.search(filename)
    return int(match.group(1)) if match else None


def _collect_records(data_dirs):
    """รวบรวม metadata ของภาพทั้งหมด (path, label, dir_idx, timestamp) โดยยังไม่ balance"""
    if isinstance(data_dirs, (str, os.PathLike)):
        dir_list = [str(data_dirs)]
    else:
        dir_list = [str(d) for d in data_dirs]

    records = []
    for dir_idx, data_dir in enumerate(dir_list):
        if not os.path.exists(data_dir):
            raise FileNotFoundError(f"Directory {data_dir} not found!")

        for filename in sorted(os.listdir(data_dir)):
            if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            label = _parse_label(filename)
            if label is None:
                continue
            records.append(
                {
                    "path": os.path.join(data_dir, filename),
                    "label": label,
                    "dir_idx": dir_idx,
                    "ts": _parse_timestamp(filename),
                }
            )
    return records


def _assign_episode_groups(records, episode_gap_ms=2000, min_groups=5):
    """แบ่งเฟรมต่อเนื่องเป็นกลุ่ม episode ตามช่องว่างของ timestamp (> 2 วินาที = คนละรอบ)"""
    if not all(r["ts"] is not None for r in records):
        return None

    ordered_indices = sorted(
        range(len(records)),
        key=lambda i: (records[i]["dir_idx"], records[i]["ts"], records[i]["path"]),
    )

    groups = np.empty(len(records), dtype=np.int64)
    current_group = 0
    prev_dir = None
    prev_ts = None

    for idx in ordered_indices:
        rec = records[idx]
        if prev_dir is not None:
            if rec["dir_idx"] != prev_dir or (rec["ts"] - prev_ts) > episode_gap_ms:
                current_group += 1
        groups[idx] = current_group
        prev_dir = rec["dir_idx"]
        prev_ts = rec["ts"]

    n_groups = current_group + 1
    if n_groups < min_groups and len(records) >= min_groups:
        chunk_edges = np.array_split(ordered_indices, max(min_groups, 10))
        for g_id, chunk in enumerate(chunk_edges):
            for idx in chunk:
                groups[idx] = g_id

    return groups


def _split_train_val_indices(records, test_size=0.2, seed=42, split_by_episode=True, episode_gap_ms=2000):
    """แบ่ง index เป็น Train / Val ก่อนทำ balancing เสมอเพื่อป้องกัน Data Leakage"""
    n_total = len(records)
    labels = np.array([r["label"] for r in records], dtype=np.int64)
    present_classes = set(labels.tolist())

    groups = (
        _assign_episode_groups(records, episode_gap_ms=episode_gap_ms)
        if split_by_episode
        else None
    )

    if groups is not None and len(np.unique(groups)) >= 2:
        unique_groups = np.unique(groups)
        group_to_indices = {int(g): np.where(groups == g)[0] for g in unique_groups}
        target_val = max(1, int(round(n_total * test_size)))

        rng = np.random.default_rng(seed)
        best_val_groups = None
        best_score = float("inf")

        n_trials = min(500, max(50, len(unique_groups) * 20))
        for _ in range(n_trials):
            perm = rng.permutation(unique_groups)
            chosen = []
            count = 0
            for g in perm:
                g_size = len(group_to_indices[int(g)])
                if count + g_size <= target_val or not chosen:
                    chosen.append(int(g))
                    count += g_size
                if count >= target_val:
                    break

            if len(chosen) >= len(unique_groups):
                continue

            val_idx = np.concatenate([group_to_indices[g] for g in chosen])
            train_groups = [int(g) for g in unique_groups if int(g) not in set(chosen)]
            train_idx = np.concatenate([group_to_indices[g] for g in train_groups])

            val_classes = set(labels[val_idx].tolist())
            train_classes = set(labels[train_idx].tolist())
            missing_penalty = (len(present_classes - val_classes) + len(present_classes - train_classes)) * 100.0
            ratio_err = abs((len(val_idx) / n_total) - test_size)
            score = missing_penalty + ratio_err

            if score < best_score:
                best_score = score
                best_val_groups = set(chosen)
                if missing_penalty == 0.0 and ratio_err < 0.015:
                    break

        if best_val_groups is not None:
            val_indices = np.concatenate([group_to_indices[g] for g in sorted(best_val_groups)])
            train_indices = np.concatenate(
                [group_to_indices[int(g)] for g in unique_groups if int(g) not in best_val_groups]
            )
            return train_indices, val_indices, groups, len(unique_groups), len(best_val_groups)

    rng = np.random.default_rng(seed)
    train_parts, val_parts = [], []
    for cls in sorted(present_classes):
        cls_idx = np.where(labels == cls)[0]
        rng.shuffle(cls_idx)
        n_val = int(round(len(cls_idx) * test_size))
        if len(cls_idx) >= 2:
            n_val = max(1, min(len(cls_idx) - 1, n_val))
        else:
            n_val = 0
        val_parts.append(cls_idx[:n_val])
        train_parts.append(cls_idx[n_val:])

    train_indices = np.concatenate(train_parts) if train_parts else np.array([], dtype=np.int64)
    val_indices = np.concatenate(val_parts) if val_parts else np.array([], dtype=np.int64)
    return train_indices, val_indices, None, 0, 0


def _load_image_bgr(img_path, img_width, img_height):
    """อ่านภาพ BGR (ตรงกับ collect_bc.py / drive.py) และย่อขนาดด้วย INTER_AREA"""
    img = cv2.imread(img_path)
    if img is None:
        return None
    if img.shape[:2] != (img_height, img_width):
        img = cv2.resize(img, (img_width, img_height), interpolation=cv2.INTER_AREA)
    return img


def _balance_specs(specs_by_class, rng):
    """บาลานซ์คลาสด้วย index (ไม่ก๊อปปี้ภาพซ้ำใน RAM)"""
    non_empty = [len(v) for v in specs_by_class.values() if len(v) > 0]
    if not non_empty:
        return []
    target_size = max(non_empty)

    balanced = []
    for cls_idx in sorted(specs_by_class.keys()):
        items = specs_by_class[cls_idx]
        if len(items) == 0:
            print(f"Warning: Train class '{IDX_TO_LABEL[cls_idx]}' has 0 images. Skipping balancing.")
            continue
        if len(items) >= target_size:
            balanced.extend(items)
        else:
            repeats = target_size // len(items)
            rem = target_size % len(items)
            extra_idx = rng.choice(len(items), size=rem, replace=False) if rem > 0 else []
            balanced.extend(items * repeats)
            balanced.extend(items[i] for i in extra_idx)
    return balanced


def _count_labels(y):
    return {IDX_TO_LABEL[c]: int(np.sum(y == c)) for c in (0, 1, 2)}


def get_data_loaders(
    data_dir,
    img_height=100,
    img_width=120,
    test_size=0.2,
    batch_size=32,
    seed=42,
    split_by_episode=True,
    episode_gap_ms=2000,
    augment_flip=False,
    balance_train=True,
    visual_dr_level="none",
    max_samples=None,
    return_meta=False,
):
    """
    โหลดและแบ่งชุดข้อมูลแบบประหยัด RAM และปลอด Data Leakage:
      1. แบ่ง Train / Validation จากรายการภาพดิบก่อน (แบ่งตาม episode จาก timestamp)
      2. เก็บภาพปกติแบบ uint8 เพียงชุดเดียว (ไม่ก๊อปปี้ภาพซ้ำในหน่วยความจำ)
      3. บาลานซ์คลาสเฉพาะชุด Train ผ่าน index (ค่าเริ่มต้นใช้ภาพปกติ ไม่ flip; เปิดเพิ่มได้ด้วย augment_flip=True)
      4. ชุด Validation เป็นภาพปกติล้วนๆ (ไม่ balance, ไม่ flip, ไม่ DR)
    """
    visual_dr_level = str(visual_dr_level).lower()
    if visual_dr_level != "none" and visual_dr_level not in VISUAL_DR_PRESETS:
        raise ValueError(f"Invalid visual_dr_level={visual_dr_level!r}. Expected none/narrow/medium/wide")

    print("Processing images from:", data_dir)
    records = _collect_records(data_dir)
    if not records:
        raise ValueError(f"No valid labeled images found in {data_dir}!")

    total_found = len(records)
    if max_samples is not None and max_samples > 0 and len(records) > max_samples:
        if all(r["ts"] is not None for r in records):
            records = sorted(records, key=lambda r: (r["dir_idx"], r["ts"], r["path"]))[:max_samples]
        else:
            rng_cap = np.random.default_rng(seed)
            keep = sorted(rng_cap.choice(len(records), size=max_samples, replace=False).tolist())
            records = [records[i] for i in keep]
        print(f"[Budget Cap] Using first {len(records)}/{total_found} raw frames (max_samples={max_samples})")

    train_idx, val_idx, groups, n_groups, n_val_groups = _split_train_val_indices(
        records,
        test_size=test_size,
        seed=seed,
        split_by_episode=split_by_episode,
        episode_gap_ms=episode_gap_ms,
    )

    train_paths = {records[i]["path"] for i in train_idx}
    val_paths = {records[i]["path"] for i in val_idx}
    assert train_paths.isdisjoint(val_paths), "Data leakage detected: overlapping image paths!"
    if groups is not None:
        train_g = set(groups[train_idx].tolist())
        val_g = set(groups[val_idx].tolist())
        assert train_g.isdisjoint(val_g), "Data leakage detected: overlapping episodes!"
        print(
            f"[Split] Episode-grouped split (gap>{episode_gap_ms}ms): "
            f"{n_groups - n_val_groups} train groups ({len(train_idx)} raw) | "
            f"{n_val_groups} val groups ({len(val_idx)} raw, {len(val_idx)/len(records)*100:.1f}%)"
        )
    else:
        print(
            f"[Split] Stratified image split (no timestamps): "
            f"{len(train_idx)} train raw | {len(val_idx)} val raw ({len(val_idx)/len(records)*100:.1f}%)"
        )

    # --- โหลดภาพ Validation (uint8 ชุดเดียว ไม่ balance, ไม่ flip, ไม่ DR) ---
    val_imgs, val_specs = [], []
    for i in val_idx:
        img = _load_image_bgr(records[i]["path"], img_width, img_height)
        if img is None:
            continue
        val_specs.append((len(val_imgs), 0, records[i]["label"]))
        val_imgs.append(img)

    if not val_imgs:
        raise ValueError("Validation set is empty after loading images!")

    val_imgs_u8 = np.stack(val_imgs, axis=0)
    y_val = np.array([s[2] for s in val_specs], dtype=np.int64)

    # --- โหลดภาพ Train (uint8 ชุดเดียว แล้วทำ balance ด้วย index) ---
    train_imgs = []
    specs_by_class = {0: [], 1: [], 2: []}
    raw_train_counts = {0: 0, 1: 0, 2: 0}

    for i in train_idx:
        img = _load_image_bgr(records[i]["path"], img_width, img_height)
        if img is None:
            continue
        lbl = records[i]["label"]
        img_pos = len(train_imgs)
        train_imgs.append(img)
        raw_train_counts[lbl] += 1

        specs_by_class[lbl].append((img_pos, 0, lbl))
        if augment_flip:
            f_lbl = FLIP_LABEL[lbl]
            specs_by_class[f_lbl].append((img_pos, 1, f_lbl))

    if not train_imgs:
        raise ValueError("Training set is empty after loading images!")

    train_imgs_u8 = np.stack(train_imgs, axis=0)
    rng = np.random.default_rng(seed)
    if balance_train:
        train_specs = _balance_specs(specs_by_class, rng)
    else:
        train_specs = [item for c in (0, 1, 2) for item in specs_by_class[c]]

    y_train = np.array([s[2] for s in train_specs], dtype=np.int64)

    ram_mb = (train_imgs_u8.nbytes + val_imgs_u8.nbytes) / (1024 * 1024)
    raw_train_named = {IDX_TO_LABEL[k]: v for k, v in raw_train_counts.items()}
    train_final_counts = _count_labels(y_train)
    val_counts = _count_labels(y_val)

    print(f"[RAM]   Stored {len(train_imgs_u8) + len(val_imgs_u8)} unique uint8 images ({ram_mb:.1f} MB)")
    print(f"[Train] Raw: {raw_train_named}")
    print(
        f"[Train] Balanced (flip={augment_flip}, balance={balance_train}, visual_dr={visual_dr_level}): "
        f"{train_final_counts} (total={len(y_train)})"
    )
    print(f"[Val]   Raw only (no flip/no duplicate/no DR): {val_counts} (total={len(y_val)})")

    train_dataset = AutoDriveDataset(train_imgs_u8, train_specs, visual_dr_level=visual_dr_level, seed=seed)
    val_dataset = AutoDriveDataset(val_imgs_u8, val_specs, visual_dr_level="none", seed=seed)

    generator = torch.Generator()
    generator.manual_seed(seed)

    # num_workers=0 บน Windows: pin_memory=False เร็วกว่า (~0.73s vs 1.13s/epoch)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=generator, pin_memory=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, pin_memory=False)

    if return_meta:
        meta = {
            "total_found": total_found,
            "total_used_raw": len(records),
            "ram_images_mb": round(ram_mb, 2),
            "split_type": "episode_grouped" if groups is not None else "stratified_image",
            "train_groups": int(n_groups - n_val_groups) if groups is not None else 0,
            "val_groups": int(n_val_groups) if groups is not None else 0,
            "train_raw_count": int(len(train_idx)),
            "train_raw_by_class": raw_train_named,
            "train_final_count": int(len(y_train)),
            "train_final_by_class": train_final_counts,
            "val_raw_count": int(len(y_val)),
            "val_by_class": val_counts,
            "augment_flip": bool(augment_flip),
            "visual_dr_level": visual_dr_level,
        }
        return train_loader, val_loader, meta

    return train_loader, val_loader
