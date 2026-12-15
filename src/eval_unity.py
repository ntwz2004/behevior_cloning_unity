"""
A1: Automated Closed-Loop Evaluation in Unity (default 30 episodes/condition).
Supports both BC / DAgger (.pth NvidiaCNN) and RL PPO (.zip Stable-Baselines3) on port 9091 (CarAgent.cs).
Outputs a CSV matching the exact column layout of sheet '3_E1_Trial_Log' in
docs/sim_to_real_experiment_plan.xlsx, and optionally appends directly into that Excel file.

Example:
  python src/eval_unity.py --type rl --model models/rl/ppo_none_s42/ppo_none_s42_lap_complete.zip --model-id M5 --condition S1F --episodes 30
  python src/eval_unity.py --type bc --model models/bc/bc_nodr_s42/bc_nodr_s42_best.pth --model-id M3 --condition S1F --episodes 30 --append-excel
"""

import argparse
import csv
from datetime import datetime
import math
import os
import sys
import time

import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from unity_env import UnityCarEnv

PROJECT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
STEP_PERIOD = 0.1  # 5 x 0.02s = 0.1s (10 Hz)

TRIAL_LOG_HEADERS = [
    "Trial No.", "Block", "Test_Env", "Model_ID", "Condition",
    "Model_Version", "Seed", "Battery (V)",
    "Outcome", "Checkpoints Passed", "Total Checkpoints", "PCR (%)",
    "Lap Time (s)", "Mean CTE", "Video File", "Notes",
]


def wilson_ci(successes, n, z=1.959964):
    if n <= 0:
        return 0.0, 0.0
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom), min(1.0, (center + margin) / denom)


class EvalBCPolicy:
    """BC / DAgger NvidiaCNN: Unity env returns RGB uint8 -> convert to BGR float32/255 CHW."""

    def __init__(self, model_path):
        import torch
        from model import NvidiaCNN

        self.torch = torch
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = NvidiaCNN().to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()

    def predict_action_idx(self, obs_rgb):
        bgr = obs_rgb[:, :, ::-1]
        with self.torch.no_grad():
            tensor = (
                self.torch.from_numpy(bgr.transpose((2, 0, 1)).copy())
                .float()
                .div(255.0)
                .unsqueeze(0)
                .to(self.device)
            )
            return int(self.torch.argmax(self.model(tensor), dim=1).item())


class EvalRLPolicy:
    """SB3 PPO policy: Unity env returns RGB uint8 HWC -> Discrete action index {0,1,2}."""

    def __init__(self, model_path):
        from gymnasium import spaces
        from stable_baselines3 import PPO

        try:
            self.model = PPO.load(model_path, device="auto")
        except Exception:
            self.model = PPO.load(
                model_path,
                device="cpu",
                custom_objects={
                    "learning_rate": 0.0,
                    "lr_schedule": lambda _: 0.0,
                    "clip_range": lambda _: 0.0,
                },
            )
        self.is_discrete = isinstance(self.model.action_space, spaces.Discrete)

    def predict_action_idx(self, obs_rgb):
        action, _ = self.model.predict(obs_rgb, deterministic=True)
        val = np.asarray(action).reshape(-1)[0]
        if self.is_discrete:
            return int(val)
        # Quantize legacy continuous [-1, 1] steering to {0: forward, 1: left, 2: right}
        s = float(val)
        if s < -0.33:
            return 1
        if s > 0.33:
            return 2
        return 0


def append_rows_to_excel(excel_path, rows):
    from openpyxl import load_workbook

    if not os.path.isfile(excel_path):
        print(f"[Excel] File not found: {excel_path} (skipped append)")
        return

    wb = load_workbook(excel_path)
    ws = wb["3_E1_Trial_Log"]

    # Find first empty Unity row (or next row after existing data)
    next_row = 5
    for r in range(5, ws.max_row + 2):
        env_val = ws.cell(r, 3).value
        outcome_val = ws.cell(r, 9).value
        if env_val is None or (env_val == "Unity" and outcome_val is None):
            next_row = r
            break
    else:
        next_row = ws.max_row + 1

    start_trial_no = next_row - 4
    for idx, row in enumerate(rows):
        r = next_row + idx
        ws.cell(r, 1, start_trial_no + idx)
        ws.cell(r, 2, row["block"])
        ws.cell(r, 3, "Unity")
        ws.cell(r, 4, row["model_id"])
        ws.cell(r, 5, row["condition"])
        ws.cell(r, 6, row["model_version"])
        ws.cell(r, 7, row["seed"])
        ws.cell(r, 8, "")
        ws.cell(r, 9, row["outcome"])
        ws.cell(r, 10, row["checkpoints"])
        ws.cell(r, 11, row["total_checkpoints"])
        ws.cell(r, 12, f'=IF(I{r}="Success",1,IF(J{r}="","",J{r}/K{r}))')
        ws.cell(r, 13, round(row["lap_time"], 2) if row["outcome"] == "Success" else "")
        ws.cell(r, 14, round(row["mean_cte"], 4))
        ws.cell(r, 15, "")
        ws.cell(r, 16, row["notes"])

    wb.save(excel_path)
    print(f"[Excel] Appended {len(rows)} Unity rows to '{excel_path}' (rows {next_row}..{next_row + len(rows) - 1})")


def parse_args():
    parser = argparse.ArgumentParser(description="A1: Automated evaluation of BC/DAgger/PPO models in Unity.")
    parser.add_argument("--type", required=True, choices=("bc", "dagger", "rl"))
    parser.add_argument("--model", required=True, help="Path ของไฟล์โมเดล (.pth หรือ .zip)")
    parser.add_argument("--model-id", default="M5", help="รหัสโมเดลในแผนการทดลอง เช่น M1..M5, B1-VD (default: M5)")
    parser.add_argument("--condition", default="S1F", choices=("S1F", "S1R", "S2F", "S2R"), help="เงื่อนไขสนามใน Unity")
    parser.add_argument("--episodes", type=int, default=30, help="จำนวนรอบทดสอบ (default: 30)")
    parser.add_argument("--total-checkpoints", type=int, default=10, help="จำนวน checkpoint รวม 1 รอบใน Unity (default: 10)")
    parser.add_argument("--seed", type=int, default=42, help="Seed metadata สำหรับบันทึก")
    parser.add_argument("--port", type=int, default=9091, help="Unity CarAgent TCP port (default: 9091)")
    parser.add_argument(
        "--append-excel",
        action="store_true",
        help="เขียนผลต่อท้ายลงชีต 3_E1_Trial_Log ใน docs/sim_to_real_experiment_plan.xlsx อัตโนมัติ",
    )
    parser.add_argument(
        "--excel-path",
        default=os.path.join("docs", "sim_to_real_experiment_plan.xlsx"),
        help="Path ไฟล์ Excel แผนการทดลอง",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    model_path = args.model
    if not os.path.isabs(model_path) and not os.path.exists(model_path):
        model_path = os.path.abspath(os.path.join(PROJECT_DIR, model_path))
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")

    policy = EvalRLPolicy(model_path) if args.type == "rl" else EvalBCPolicy(model_path)
    env = UnityCarEnv(port=args.port, dr_mode="none")

    model_version = os.path.basename(model_path)
    rows = []
    infer_times_ms = []

    print(
        f"[A1 Unity Eval] type={args.type} | model_id={args.model_id} | cond={args.condition} | "
        f"episodes={args.episodes} | model={model_version}"
    )

    try:
        for ep in range(1, args.episodes + 1):
            obs, _ = env.reset()
            done = False
            steps = 0
            checkpoints = 0
            dev_sum = 0.0
            dev_steps = 0
            last_sim_time = 0.0
            final_event = "timeout"

            while not done:
                t0 = time.monotonic()
                action_idx = policy.predict_action_idx(obs)
                infer_times_ms.append((time.monotonic() - t0) * 1000.0)

                obs, _, terminated, truncated, info = env.step(action_idx)
                steps += 1
                if "sim_time" in info:
                    last_sim_time = float(info["sim_time"])
                event = info.get("event", "driving")

                if event == "checkpoint":
                    checkpoints += 1
                elif event == "driving":
                    dev_sum += float(info.get("deviation", 0.0))
                    dev_steps += 1

                if terminated or truncated:
                    done = True
                    final_event = event

            if final_event == "lap_complete":
                outcome = "Success"
                checkpoints = args.total_checkpoints
            elif final_event == "crash":
                outcome = "Collision"
            elif final_event == "off_track":
                outcome = "Off-track"
            else:
                outcome = "Timeout"

            pcr = min(1.0, checkpoints / max(1, args.total_checkpoints))
            lap_time = round(last_sim_time, 2) if last_sim_time > 0.0 else round(steps * STEP_PERIOD, 2)
            mean_cte = dev_sum / dev_steps if dev_steps > 0 else 0.0

            row = {
                "trial_no": ep,
                "block": f"SIM-{args.condition}",
                "model_id": args.model_id,
                "condition": args.condition,
                "model_version": model_version,
                "seed": args.seed,
                "outcome": outcome,
                "checkpoints": checkpoints,
                "total_checkpoints": args.total_checkpoints,
                "pcr": pcr,
                "lap_time": lap_time,
                "mean_cte": mean_cte,
                "notes": f"steps={steps}, event={final_event}",
            }
            rows.append(row)
            print(
                f"  Ep {ep:02d}/{args.episodes} | {outcome:<9} | "
                f"CP={checkpoints:2d}/{args.total_checkpoints} ({pcr * 100:5.1f}%) | "
                f"t={lap_time:6.2f}s | CTE={mean_cte:.3f}"
            )
    finally:
        env.close()

    # Summary
    n = len(rows)
    n_pass = sum(1 for r in rows if r["outcome"] == "Success")
    n_col = sum(1 for r in rows if r["outcome"] == "Collision")
    n_off = sum(1 for r in rows if r["outcome"] == "Off-track")
    n_to = sum(1 for r in rows if r["outcome"] == "Timeout")
    sr = n_pass / n if n else 0.0
    w_lo, w_hi = wilson_ci(n_pass, n)
    pcrs = [r["pcr"] * 100.0 for r in rows]
    med_inf = float(np.median(infer_times_ms)) if infer_times_ms else 0.0

    print("\n================ A1 UNITY SUMMARY ================")
    print(f"Model: {args.model_id} ({model_version}) | Condition: {args.condition} | N={n}")
    print(f"Success Rate: {n_pass}/{n} = {sr * 100:.1f}%  (Wilson 95% CI: [{w_lo * 100:.1f}%, {w_hi * 100:.1f}%])")
    print(f"PCR (%):      Mean={np.mean(pcrs):.1f}% | Median={np.median(pcrs):.1f}%")
    print(f"Failures:     Collision={n_col} | Off-track={n_off} | Timeout={n_to}")
    print(f"Inference:    Median={med_inf:.2f} ms")
    print("==================================================")

    # Save CSV
    out_dir = os.path.join(PROJECT_DIR, "logs", "eval_unity")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"eval_a1_{args.model_id}_{args.condition}_{stamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(TRIAL_LOG_HEADERS)
        for r in rows:
            writer.writerow([
                r["trial_no"], r["block"], "Unity", r["model_id"], r["condition"],
                r["model_version"], r["seed"], "",
                r["outcome"], r["checkpoints"], r["total_checkpoints"], f"{r['pcr'] * 100:.1f}%",
                f"{r['lap_time']:.2f}" if r["outcome"] == "Success" else "",
                f"{r['mean_cte']:.4f}", "", r["notes"],
            ])
    print(f"[CSV] Saved: {csv_path}")

    if args.append_excel:
        excel_path = args.excel_path
        if not os.path.isabs(excel_path):
            excel_path = os.path.abspath(os.path.join(PROJECT_DIR, excel_path))
        append_rows_to_excel(excel_path, rows)


if __name__ == "__main__":
    main()
