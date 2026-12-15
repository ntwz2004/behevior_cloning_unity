"""
A2: Open-Loop Evaluation on Real Expert Images (MAE & 3-Class Accuracy).
Evaluates Unity-trained (or Real-trained) BC / DAgger (.pth) and PPO (.zip) models
offline on real-world labeled images ({label}_{timestamp}.jpg) without running the robot.
Supports both single-frame (N_STACK=1) and legacy 4-frame stacked PPO models.

Example:
  python src/eval_open_loop.py --type bc --model models/bc/bc_nodr_s42/bc_nodr_s42_best.pth --data-dir datasets/real_s1f
  python src/eval_open_loop.py --type rl --model models/rl/ppo_none_s42/ppo_none_s42_lap_complete.zip --data-dir datasets/real_s1f --real-sr 0.30
"""

import argparse
from collections import deque
import csv
from datetime import datetime
import os
import re
import sys

import cv2
import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

PROJECT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
OBS_WIDTH = 120
OBS_HEIGHT = 100

LABEL_TO_IDX = {"forward": 0, "left": 1, "right": 2}
IDX_TO_LABEL = {0: "forward", 1: "left", 2: "right"}
IDX_TO_STEER = {0: 0.0, 1: -1.0, 2: 1.0}
TIMESTAMP_RE = re.compile(r"_(\d+)\.(?:jpg|jpeg|png)$", re.IGNORECASE)


def parse_label(filename):
    prefix = filename.lower().split("_", 1)[0]
    if prefix in LABEL_TO_IDX:
        return LABEL_TO_IDX[prefix]
    for k, v in LABEL_TO_IDX.items():
        if k in filename.lower():
            return v
    return None


def parse_timestamp(filename):
    m = TIMESTAMP_RE.search(filename)
    return int(m.group(1)) if m else 0


def prepare_bgr(img_bgr):
    h, w = img_bgr.shape[:2]
    if (h, w) != (OBS_HEIGHT, OBS_WIDTH):
        target_ratio = OBS_WIDTH / OBS_HEIGHT
        if w / h > target_ratio:
            new_w = int(round(h * target_ratio))
            left = (w - new_w) // 2
            img_bgr = img_bgr[:, left:left + new_w]
        elif w / h < target_ratio:
            new_h = int(round(w / target_ratio))
            top = (h - new_h) // 2
            img_bgr = img_bgr[top:top + new_h, :]
        img_bgr = cv2.resize(img_bgr, (OBS_WIDTH, OBS_HEIGHT), interpolation=cv2.INTER_AREA)
    return img_bgr


def load_ordered_images(data_dir):
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")
    records = []
    for fname in os.listdir(data_dir):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        lbl = parse_label(fname)
        if lbl is None:
            continue
        records.append((parse_timestamp(fname), fname, os.path.join(data_dir, fname), lbl))
    records.sort(key=lambda x: (x[0], x[1]))
    return records


def eval_bc(model_path, records):
    import torch
    from model import NvidiaCNN

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NvidiaCNN().to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    y_true, y_pred, s_true, s_pred = [], [], [], []
    with torch.no_grad():
        for _, _, path, lbl in records:
            img = cv2.imread(path)
            if img is None:
                continue
            bgr = prepare_bgr(img)
            tensor = (
                torch.from_numpy(bgr.transpose((2, 0, 1)).copy())
                .float()
                .div(255.0)
                .unsqueeze(0)
                .to(device)
            )
            pred_cls = int(torch.argmax(model(tensor), dim=1).item())
            y_true.append(lbl)
            y_pred.append(pred_cls)
            s_true.append(IDX_TO_STEER[lbl])
            s_pred.append(IDX_TO_STEER[pred_cls])
    return np.array(y_true), np.array(y_pred), np.array(s_true), np.array(s_pred)


def eval_rl(model_path, records, episode_gap_ms=2000):
    from gymnasium import spaces
    from stable_baselines3 import PPO

    try:
        model = PPO.load(model_path, device="auto")
    except Exception:
        model = PPO.load(
            model_path,
            device="cpu",
            custom_objects={
                "learning_rate": 0.0,
                "lr_schedule": lambda _: 0.0,
                "clip_range": lambda _: 0.0,
            },
        )

    obs_shape = model.observation_space.shape
    channels = obs_shape[0] if obs_shape[0] in (3, 12) else obs_shape[-1]
    n_stack = max(1, channels // 3)
    is_discrete = isinstance(model.action_space, spaces.Discrete)

    stack = deque(maxlen=n_stack)
    prev_ts = None

    y_true, y_pred, s_true, s_pred = [], [], [], []
    for ts, _, path, lbl in records:
        img = cv2.imread(path)
        if img is None:
            continue
        rgb = cv2.cvtColor(prepare_bgr(img), cv2.COLOR_BGR2RGB)

        # Reset frame stack on episode gap (> 2s) to match real rollout behavior
        if prev_ts is not None and ts > 0 and (ts - prev_ts) > episode_gap_ms:
            stack.clear()
        prev_ts = ts

        if not stack and n_stack > 1:
            for _ in range(n_stack - 1):
                stack.append(np.zeros_like(rgb))
        stack.append(rgb)
        obs = np.concatenate(list(stack), axis=-1) if n_stack > 1 else rgb

        action, _ = model.predict(obs, deterministic=True)
        val = np.asarray(action).reshape(-1)[0]
        if is_discrete:
            pred_cls = int(val)
            pred_steer = IDX_TO_STEER[pred_cls]
        else:
            pred_steer = float(np.clip(val, -1.0, 1.0))
            pred_cls = 1 if pred_steer < -0.33 else (2 if pred_steer > 0.33 else 0)

        y_true.append(lbl)
        y_pred.append(pred_cls)
        s_true.append(IDX_TO_STEER[lbl])
        s_pred.append(pred_steer)

    return np.array(y_true), np.array(y_pred), np.array(s_true), np.array(s_pred)


def diagnose_gap(mae, real_sr):
    if mae > 0.35:
        return "Visual Gap สูง (MAE สูง -> ปัญหาหลักอยู่ที่การมองเห็น/ภาพ)"
    if real_sr is not None and real_sr < 0.60:
        return "Dynamics / Latency / Compounding Gap (MAE ต่ำ แต่ Closed-loop SR ต่ำ)"
    if real_sr is not None:
        return "ถ่ายโอนได้ดีทั้งภาพและพลวัต"
    return "MAE ต่ำ (เทียบกับ Closed-loop Real SR เพื่อสรุป Visual vs Dynamics)"


def parse_args():
    parser = argparse.ArgumentParser(description="A2: Open-loop MAE & Accuracy evaluation on real expert images.")
    parser.add_argument("--type", required=True, choices=("bc", "dagger", "rl"))
    parser.add_argument("--model", required=True, help="Path ของไฟล์โมเดล (.pth หรือ .zip)")
    parser.add_argument("--data-dir", required=True, help="โฟลเดอร์ชุดภาพจริงจาก log ผู้สอน")
    parser.add_argument("--model-id", default="", help="รหัสโมเดล เช่น M3, M4, M5")
    parser.add_argument("--condition", default="", help="ชื่อเงื่อนไข เช่น S1F, S2F")
    parser.add_argument("--real-sr", type=float, default=None, help="Closed-loop Real SR (0.0-1.0) สำหรับช่วยวินิจฉัย")
    return parser.parse_args()


def main():
    args = parse_args()

    model_path = args.model if os.path.isabs(args.model) or os.path.exists(args.model) else os.path.join(PROJECT_DIR, args.model)
    data_dir = args.data_dir if os.path.isabs(args.data_dir) or os.path.exists(args.data_dir) else os.path.join(PROJECT_DIR, args.data_dir)

    records = load_ordered_images(data_dir)
    if not records:
        raise ValueError(f"No labeled images found in {data_dir}")

    if args.type == "rl":
        y_true, y_pred, s_true, s_pred = eval_rl(model_path, records)
    else:
        y_true, y_pred, s_true, s_pred = eval_bc(model_path, records)

    n = len(y_true)
    mae = float(np.mean(np.abs(s_pred - s_true)))
    acc = float(np.mean(y_pred == y_true)) * 100.0

    cm = np.zeros((3, 3), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[int(t), int(p)] += 1

    per_class_acc = {}
    for c in (0, 1, 2):
        total_c = int(cm[c].sum())
        per_class_acc[IDX_TO_LABEL[c]] = (100.0 * cm[c, c] / total_c) if total_c > 0 else float("nan")
    valid_cls_accs = [v for v in per_class_acc.values() if not np.isnan(v)]
    macro_acc = float(np.mean(valid_cls_accs)) if valid_cls_accs else 0.0

    diagnosis = diagnose_gap(mae, args.real_sr)

    print("\n================ A2 OPEN-LOOP SUMMARY ================")
    print(f"Model:      {args.model_id or os.path.basename(model_path)} ({args.type})")
    print(f"Dataset:    {data_dir} (N={n})")
    print(f"Open-loop MAE:   {mae:.4f}")
    print(f"3-Class Acc:     {acc:.2f}%  |  Macro Acc: {macro_acc:.2f}%")
    print(
        f"Per-Class Acc:   forward={per_class_acc['forward']:.1f}% | "
        f"left={per_class_acc['left']:.1f}% | right={per_class_acc['right']:.1f}%"
    )
    print("Confusion Matrix (rows=True [F,L,R], cols=Pred [F,L,R]):")
    for c in (0, 1, 2):
        print(f"  {IDX_TO_LABEL[c]:<8}: {cm[c].tolist()}")
    print(f"Diagnosis:  {diagnosis}")
    print("======================================================")

    out_dir = os.path.join(PROJECT_DIR, "logs", "eval_a2")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = args.model_id or os.path.splitext(os.path.basename(model_path))[0]
    csv_path = os.path.join(out_dir, f"eval_a2_{tag}_{args.condition or 'all'}_{stamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model_ID", "Model_File", "Type", "Condition", "Dataset", "N",
            "Open_Loop_MAE", "Acc_3Class (%)", "Macro_Acc (%)",
            "Acc_Forward (%)", "Acc_Left (%)", "Acc_Right (%)", "Real_SR", "Diagnosis",
        ])
        writer.writerow([
            args.model_id or tag, os.path.basename(model_path), args.type, args.condition,
            data_dir, n, f"{mae:.4f}", f"{acc:.2f}", f"{macro_acc:.2f}",
            f"{per_class_acc['forward']:.2f}", f"{per_class_acc['left']:.2f}", f"{per_class_acc['right']:.2f}",
            "" if args.real_sr is None else f"{args.real_sr:.4f}", diagnosis,
        ])
    print(f"[CSV] Saved: {csv_path}")


if __name__ == "__main__":
    main()
