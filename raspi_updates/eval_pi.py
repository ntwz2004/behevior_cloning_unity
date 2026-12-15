"""
Real-World Autonomous Evaluation Logger for Raspberry Pi (A1 / E1 / E3 / E4).
Copy this file into behevior_cloning_raspi/src/eval_pi.py.

Features:
  - Runs BC/DAgger (.pth) or PPO (.zip) at locked 10 Hz with end-to-end latency measurement.
  - Press Ctrl+C (or hit --timeout 60s) as soon as the car finishes, collides, or goes off-track.
  - Prompts immediately for Outcome, Checkpoints Passed (0..10), Battery (V), and Notes.
  - Saves CSV in the EXACT column layout of '3_E1_Trial_Log' in docs/sim_to_real_experiment_plan.xlsx!

Example:
  python src/eval_pi.py --type rl --model models/ppo_none_s42_lap_complete.zip --model-id M5 --condition S1F --trials 10
  python src/eval_pi.py --type bc --model models/bc_nodr_s42_best.pth --model-id M3 --condition S1F --trials 10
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
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import car_config as car
from benchmark_a4_pi import load_policy

TRIAL_LOG_HEADERS = [
    "Trial No.", "Block", "Test_Env", "Model_ID", "Condition",
    "Model_Version", "Seed", "Battery (V)",
    "Outcome", "Checkpoints Passed", "Total Checkpoints", "PCR (%)",
    "Lap Time (s)", "Mean CTE", "Video File", "Notes",
]

OUTCOME_MAP = {"1": "Success", "2": "Collision", "3": "Off-track", "4": "Timeout"}


def wilson_ci(k, n, z=1.959964):
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom), min(1.0, (center + margin) / denom)


def main():
    parser = argparse.ArgumentParser(description="Real-world autonomous trial runner & logger (Pi).")
    parser.add_argument("--type", required=True, choices=("bc", "dagger", "rl"))
    parser.add_argument("--model", required=True, help="Path to .pth or .zip model")
    parser.add_argument("--model-id", required=True, help="Model ID e.g. M1..M5, B1-VD, B2-R3")
    parser.add_argument("--condition", required=True, choices=("S1F", "S1R", "S2F", "S2R"))
    parser.add_argument("--trials", type=int, default=10, help="Number of trials (default: 10)")
    parser.add_argument("--total-checkpoints", type=int, default=10, help="Checkpoints per lap (default: 10)")
    parser.add_argument("--timeout", type=float, default=60.0, help="Max trial duration in seconds (default: 60)")
    parser.add_argument("--block", default="REAL-B1", help="Block label (e.g. S1F-B1)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    act_fn, use_rgb = load_policy(args.type, args.model)
    model_version = os.path.basename(args.model)

    out_dir = os.path.join(PROJECT_ROOT, "logs", "eval_real")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"eval_real_{args.model_id}_{args.condition}_{stamp}.csv")

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(TRIAL_LOG_HEADERS)

    cam = car.open_camera()
    car.setup_gpio()
    rows = []

    print(f"[Eval Pi] {args.model_id} ({model_version}) | {args.condition} | {args.trials} trials")
    print("          During each trial, press Ctrl+C immediately when the car finishes/crashes/exits track.")

    try:
        for trial in range(1, args.trials + 1):
            batt = input(f"\n[Trial {trial}/{args.trials}] Place car on start mark. Battery (V) [Enter to skip] or 'q' to quit: ").strip()
            if batt.lower() == "q":
                break

            video_file = f"{args.model_id}_{args.condition}_t{trial:02d}.mp4"
            print("  Driving! Press Ctrl+C to stop...")

            timer = car.LoopTimer(car.CONTROL_PERIOD)
            timer.reset()
            e2e_ms_list = []
            t_run_start = time.monotonic()
            timed_out = False

            try:
                while True:
                    t0 = time.monotonic()
                    if t0 - t_run_start >= args.timeout:
                        timed_out = True
                        break
                    raw = cam.capture_array()
                    obs = car.prepare_observation(raw, car.OBS_WIDTH, car.OBS_HEIGHT, rgb=use_rgb)
                    steering = act_fn(obs)
                    car.drive_from_steering(steering)
                    e2e_ms_list.append((time.monotonic() - t0) * 1000.0)
                    timer.sleep()
            except KeyboardInterrupt:
                pass
            finally:
                car.stop()

            elapsed = time.monotonic() - t_run_start
            med_e2e = float(np.median(e2e_ms_list)) if e2e_ms_list else 0.0
            eff_fps = len(e2e_ms_list) / max(elapsed, 1e-6)
            print(f"  Stopped after {elapsed:.2f}s | steps={len(e2e_ms_list)} | FPS={eff_fps:.1f} | med_e2e={med_e2e:.1f}ms | overruns={timer.overruns}")

            if timed_out:
                outcome = "Timeout"
            else:
                ans = ""
                while ans not in OUTCOME_MAP:
                    ans = input("  Outcome [1=Success, 2=Collision, 3=Off-track, 4=Timeout]: ").strip()
                outcome = OUTCOME_MAP[ans]

            if outcome == "Success":
                cp = args.total_checkpoints
            else:
                cp_in = input(f"  Checkpoints passed (0..{args.total_checkpoints}): ").strip()
                cp = int(cp_in) if cp_in.isdigit() else 0

            note_in = input("  Notes (optional): ").strip()
            pcr = min(1.0, cp / max(1, args.total_checkpoints))
            note = f"fps={eff_fps:.1f}, med_e2e={med_e2e:.1f}ms, overruns={timer.overruns}" + (f"; {note_in}" if note_in else "")

            row_vals = [
                trial, args.block, "Real", args.model_id, args.condition,
                model_version, args.seed, batt,
                outcome, cp, args.total_checkpoints, f"{pcr * 100:.1f}%",
                f"{elapsed:.2f}" if outcome == "Success" else "",
                "", video_file, note,
            ]
            rows.append((outcome, pcr))
            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(row_vals)
    finally:
        cam.stop()
        car.cleanup_gpio()

    n = len(rows)
    if n > 0:
        k = sum(1 for o, _ in rows if o == "Success")
        lo, hi = wilson_ci(k, n)
        print(f"\n[Done] {args.model_id} {args.condition}: SR={k}/{n} ({k/n*100:.1f}%, Wilson 95% CI [{lo*100:.1f}%, {hi*100:.1f}%])")
        print(f"[CSV]  Saved: {csv_path}")


if __name__ == "__main__":
    main()
