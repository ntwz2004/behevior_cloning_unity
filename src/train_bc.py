import argparse
import csv
from datetime import datetime
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

try:
    from openpyxl import Workbook
    from openpyxl.styles import Font
except ImportError:
    Workbook = None
    Font = None

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from train_datasets.dataset import VISUAL_DR_PRESETS, get_data_loaders
from model import NvidiaCNN

PROJECT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
CLASS_STEERING_TENSOR = torch.tensor([0.0, -1.0, 1.0], dtype=torch.float32)


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def save_bc_training_log(log_dir, run_tag, start_dt, end_dt, wall_seconds, epoch_rows, settings, best_info):
    """บันทึกประวัติการเทรน BC/DAgger ลง CSV และ Excel (Summary / Epochs / Settings)"""
    os.makedirs(log_dir, exist_ok=True)
    stamp = start_dt.strftime("%Y%m%d_%H%M%S")
    base = f"train_bc_{run_tag}_{stamp}"
    csv_path = os.path.join(log_dir, base + "_epochs.csv")
    xlsx_path = os.path.join(log_dir, base + ".xlsx")

    headers = [
        "Epoch", "Train Loss", "Train Acc (%)", "Val Loss",
        "Val Acc (%)", "Val Steering MAE", "Saved Best",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        for r in epoch_rows:
            writer.writerow([
                r["epoch"], round(r["train_loss"], 5), round(r["train_acc"], 2),
                round(r["val_loss"], 5), round(r["val_acc"], 2), round(r["val_mae"], 4),
                "YES" if r["saved"] else "",
            ])

    if Workbook is None:
        return csv_path, None

    wb = Workbook()
    ws_sum = wb.active
    ws_sum.title = "Summary"
    summary_rows = [
        ("Metric", "Value"),
        ("Run tag", run_tag),
        ("Start", start_dt.strftime("%Y-%m-%d %H:%M:%S")),
        ("End", end_dt.strftime("%Y-%m-%d %H:%M:%S")),
        ("Wall-clock time (s)", round(wall_seconds, 2)),
        ("Wall-clock time (min)", round(wall_seconds / 60.0, 3)),
        ("Best epoch", best_info["epoch"]),
        ("Best val loss", round(best_info["val_loss"], 5)),
        ("Best val acc (%)", round(best_info["val_acc"], 2)),
        ("Best val steering MAE", round(best_info["val_mae"], 4)),
        ("Saved model path", best_info["model_path"]),
        ("Epochs CSV", csv_path),
    ]
    for row in summary_rows:
        ws_sum.append(row)
    for cell in ws_sum[1]:
        cell.font = Font(bold=True)
    ws_sum.column_dimensions["A"].width = 30
    ws_sum.column_dimensions["B"].width = 62

    ws_ep = wb.create_sheet("Epochs")
    ws_ep.append(headers)
    for r in epoch_rows:
        ws_ep.append([
            r["epoch"], round(r["train_loss"], 5), round(r["train_acc"], 2),
            round(r["val_loss"], 5), round(r["val_acc"], 2), round(r["val_mae"], 4),
            "YES" if r["saved"] else "",
        ])
    for cell in ws_ep[1]:
        cell.font = Font(bold=True)
    ws_ep.freeze_panes = "A2"

    ws_cfg = wb.create_sheet("Settings")
    ws_cfg.append(("Setting", "Value"))
    for k, v in settings.items():
        ws_cfg.append((k, str(v)))
    for cell in ws_cfg[1]:
        cell.font = Font(bold=True)
    ws_cfg.column_dimensions["A"].width = 32
    ws_cfg.column_dimensions["B"].width = 62

    wb.save(xlsx_path)
    return csv_path, xlsx_path


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train or fine-tune NvidiaCNN (BC / DAgger / B1 Visual DR / B2 HG-DAgger Fine-tune)."
    )
    parser.add_argument(
        "--data-dirs",
        nargs="+",
        default=[os.path.join("datasets", "forward_obstacle")],
        help="โฟลเดอร์ชุดข้อมูล 1 โฟลเดอร์ขึ้นไป (เช่น datasets/forward_normal datasets/dagger_unity_1)",
    )
    parser.add_argument(
        "--dr-level",
        default="none",
        choices=("none", "narrow", "medium", "wide"),
        help="Visual Domain Randomization เฉพาะชุด Train (B1): none | narrow | medium | wide (default: none)",
    )
    parser.add_argument(
        "--init-model",
        default="",
        help="Path ของโมเดล .pth ตั้งต้นสำหรับ Fine-tune ต่อ (ใช้ใน B2: นำ BC(Unity) มาปรับต่อด้วยข้อมูลรถจริง)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=0,
        help="จำกัดจำนวนภาพดิบสูงสุดสำหรับเทียบงบข้อมูลเท่ากัน (B2 เช่น 300, 600, 900; 0 = ใช้ทั้งหมด)",
    )
    parser.add_argument("--epochs", type=int, default=30, help="จำนวน epoch (default: 30)")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size (default: 32)")
    parser.add_argument("--lr", type=float, default=1e-4, help="Learning rate (default: 0.0001)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument("--test-size", type=float, default=0.2, help="Validation split ratio (default: 0.2)")
    parser.add_argument("--flip", action="store_true", help="เปิด Horizontal Flip เพิ่มในชุด Train (ค่าเริ่มต้น: ปิด ใช้ภาพปกติ + balance พอ)")
    parser.add_argument("--no-balance", action="store_true", help="ปิด Class Balancing ในชุด Train")
    parser.add_argument(
        "--run-name",
        default="",
        help="ชื่อรอบเทรนสำหรับแยกโฟลเดอร์ models/bc/<run_name>/ (เว้นว่างจะตั้งอัตโนมัติ)",
    )
    parser.add_argument(
        "--output",
        default="",
        help="ระบุ path ไฟล์ .pth ปลายทางเอง (ถ้าเว้นว่างจะเซฟลง models/bc/<run_tag>/<run_tag>_best.pth)",
    )
    return parser.parse_args()


def resolve_path(path_str):
    if not path_str:
        return ""
    if os.path.isabs(path_str) or os.path.exists(path_str):
        return os.path.abspath(path_str)
    return os.path.abspath(os.path.join(PROJECT_DIR, path_str))


def train_model():
    args = parse_args()
    set_seed(args.seed)

    data_dirs = [resolve_path(d) for d in args.data_dirs]
    init_model_path = resolve_path(args.init_model) if args.init_model else ""

    if args.run_name:
        run_tag = args.run_name
    else:
        prefix = "bc_ft" if init_model_path else "bc"
        cap_part = f"_n{args.max_samples}" if args.max_samples > 0 else ""
        dr_part = f"_dr_{args.dr_level}" if args.dr_level != "none" else "_nodr"
        run_tag = f"{prefix}{dr_part}{cap_part}_s{args.seed}"

    models_dir = os.path.join(PROJECT_DIR, "models", "bc", run_tag)
    log_dir = os.path.join(PROJECT_DIR, "logs", "bc", run_tag)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    output_path = resolve_path(args.output) if args.output else os.path.join(models_dir, f"{run_tag}_best.pth")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if torch.cuda.is_available():
        device = torch.device("cuda")
        torch.backends.cudnn.benchmark = True
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    print(f"[Hardware] device={device} | seed={args.seed}")
    print(f"[Config]   run={run_tag} | dr_level={args.dr_level} | init_model={init_model_path or 'scratch'}")
    print(f"[Paths]    model -> {output_path}")
    print(f"[Paths]    logs  -> {log_dir}")

    train_loader, val_loader, meta = get_data_loaders(
        data_dirs if len(data_dirs) > 1 else data_dirs[0],
        img_width=120,
        img_height=100,
        test_size=args.test_size,
        batch_size=args.batch_size,
        seed=args.seed,
        augment_flip=args.flip,
        balance_train=not args.no_balance,
        visual_dr_level=args.dr_level,
        max_samples=args.max_samples if args.max_samples > 0 else None,
        return_meta=True,
    )

    model = NvidiaCNN().to(device)
    if init_model_path:
        if not os.path.isfile(init_model_path):
            raise FileNotFoundError(f"Init model not found: {init_model_path}")
        model.load_state_dict(torch.load(init_model_path, map_location=device))
        print(f"[Fine-tune] Loaded initial weights from: {init_model_path}")

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    steering_lut = CLASS_STEERING_TENSOR.to(device)

    best_val_loss = float("inf")
    best_info = {"epoch": 0, "val_loss": float("inf"), "val_acc": 0.0, "val_mae": 0.0, "model_path": output_path}
    epoch_rows = []

    start_dt = datetime.now()
    start_mono = time.monotonic()

    print("\nStarting training...\n")
    for epoch in range(args.epochs):
        # --- Training Phase ---
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0

        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            train_total += targets.size(0)
            train_correct += predicted.eq(targets).sum().item()

        epoch_train_loss = train_loss / train_total
        epoch_train_acc = 100.0 * train_correct / train_total

        # --- Validation Phase ---
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        val_abs_err = 0.0

        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)

                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                val_total += targets.size(0)
                val_correct += predicted.eq(targets).sum().item()
                val_abs_err += torch.abs(steering_lut[predicted] - steering_lut[targets]).sum().item()

        epoch_val_loss = val_loss / val_total
        epoch_val_acc = 100.0 * val_correct / val_total
        epoch_val_mae = val_abs_err / val_total

        saved = False
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), output_path)
            saved = True
            best_info = {
                "epoch": epoch + 1,
                "val_loss": epoch_val_loss,
                "val_acc": epoch_val_acc,
                "val_mae": epoch_val_mae,
                "model_path": output_path,
            }

        epoch_rows.append(
            {
                "epoch": epoch + 1,
                "train_loss": epoch_train_loss,
                "train_acc": epoch_train_acc,
                "val_loss": epoch_val_loss,
                "val_acc": epoch_val_acc,
                "val_mae": epoch_val_mae,
                "saved": saved,
            }
        )

        marker = " [Saved]" if saved else ""
        print(
            f"Epoch {epoch + 1:02d}/{args.epochs} | "
            f"Train Loss: {epoch_train_loss:.4f} Acc: {epoch_train_acc:6.2f}% | "
            f"Val Loss: {epoch_val_loss:.4f} Acc: {epoch_val_acc:6.2f}% MAE: {epoch_val_mae:.4f}{marker}"
        )

    wall_seconds = time.monotonic() - start_mono
    end_dt = datetime.now()

    settings = {
        "run_tag": run_tag,
        "device": str(device),
        "seed": args.seed,
        "data_dirs": "; ".join(data_dirs),
        "init_model": init_model_path or "scratch",
        "max_samples": args.max_samples if args.max_samples > 0 else "all",
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "test_size": args.test_size,
        "augment_flip": args.flip,
        "balance_train": not args.no_balance,
        "visual_dr_level": args.dr_level,
        "loss": "CrossEntropyLoss (3 classes: forward, left, right)",
        "color_order": "BGR (float32 / 255.0)",
        "obs_size": "120x100",
    }
    for k, v in meta.items():
        settings[f"dataset.{k}"] = v
    if args.dr_level in VISUAL_DR_PRESETS:
        for k, v in VISUAL_DR_PRESETS[args.dr_level].items():
            settings[f"visual_dr.{k}"] = v

    csv_path, xlsx_path = save_bc_training_log(
        log_dir, run_tag, start_dt, end_dt, wall_seconds, epoch_rows, settings, best_info
    )

    print(f"\nTraining completed in {wall_seconds:.1f}s ({wall_seconds / 60.0:.2f} min)")
    print(f"[Model] Best saved to: {output_path} (epoch {best_info['epoch']}, val_loss={best_info['val_loss']:.4f}, val_acc={best_info['val_acc']:.2f}%)")
    print(f"[Log]   CSV:   {csv_path}")
    if xlsx_path:
        print(f"[Log]   Excel: {xlsx_path}")


if __name__ == "__main__":
    train_model()
