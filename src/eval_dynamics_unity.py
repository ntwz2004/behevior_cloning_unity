"""
A4 (Unity Side): Standardized Open-Loop Steering Sequence & Latency Benchmark.
Sends the EXACT same 10 Hz open-loop steering sequence as raspi_updates/benchmark_a4_pi.py:
  [straight 1.5s (15 steps) -> left 1.5s (15 steps) -> straight 1.0s (10 steps) -> right 1.5s (15 steps)]
for N repetitions (default 5) to Unity CarAgent (port 9091) with DR disabled,
measuring per-step round-trip latency and effective FPS.

Example:
  python src/eval_dynamics_unity.py --reps 5 --port 9091
"""

import argparse
import csv
from datetime import datetime
import os
import sys
import time

import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from unity_env import UnityCarEnv

PROJECT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))

# Standard A4 sequence at 10 Hz (0.1s/step): action_idx 0=forward, 1=left, 2=right
# Matches raspi_updates/benchmark_a4_pi.py step-for-step!
A4_SEGMENTS = [
    ("straight_1", 0, 15),   # 1.5 s
    ("left_turn",  1, 15),   # 1.5 s
    ("straight_2", 0, 10),   # 1.0 s
    ("right_turn", 2, 15),   # 1.5 s
]


def parse_args():
    parser = argparse.ArgumentParser(description="A4 Unity open-loop steering sequence & latency test.")
    parser.add_argument("--reps", type=int, default=5, help="จำนวนรอบซ้ำ (default: 5)")
    parser.add_argument("--port", type=int, default=9091, help="Unity CarAgent port (default: 9091)")
    return parser.parse_args()


def main():
    args = parse_args()
    env = UnityCarEnv(port=args.port, dr_mode="none")

    step_rows = []
    latencies_ms = []

    print(f"[A4 Unity] Running standardized 5.5s (55-step) open-loop sequence x {args.reps} reps on port {args.port}...")
    try:
        for rep in range(1, args.reps + 1):
            env.reset()
            step_idx = 0
            rep_start = time.monotonic()
            ended_early = False

            for seg_name, action_idx, count in A4_SEGMENTS:
                for _ in range(count):
                    t0 = time.monotonic()
                    _, _, terminated, truncated, info = env.step(action_idx)
                    dt_ms = (time.monotonic() - t0) * 1000.0
                    latencies_ms.append(dt_ms)
                    step_idx += 1

                    step_rows.append({
                        "rep": rep,
                        "step": step_idx,
                        "sim_time_s": round(step_idx * 0.1, 2),
                        "segment": seg_name,
                        "action_idx": action_idx,
                        "step_latency_ms": round(dt_ms, 3),
                        "event": info.get("event", "driving"),
                        "deviation": round(float(info.get("deviation", 0.0)), 4),
                    })
                    if terminated or truncated:
                        ended_early = True
                        print(f"  Rep {rep}: ended early at step {step_idx} ({info.get('event')})")
                        break
                if ended_early:
                    break

            wall = time.monotonic() - rep_start
            print(f"  Rep {rep}/{args.reps} finished: {step_idx} steps in {wall:.2f}s wall-time ({step_idx / max(wall, 1e-6):.1f} step/s)")
    finally:
        env.close()

    arr = np.array(latencies_ms, dtype=np.float64)
    med_ms = float(np.median(arr)) if len(arr) else 0.0
    p95_ms = float(np.percentile(arr, 95)) if len(arr) else 0.0
    max_ms = float(np.max(arr)) if len(arr) else 0.0
    overrun_pct = float(np.mean(arr > 100.0) * 100.0) if len(arr) else 0.0
    eff_fps = 1000.0 / float(np.mean(arr)) if len(arr) and np.mean(arr) > 0 else 0.0

    print("\n================ A4 UNITY LATENCY SUMMARY ================")
    print(f"Total Steps:  {len(arr)}")
    print(f"Step Latency: Median={med_ms:.2f} ms | P95={p95_ms:.2f} ms | Max={max_ms:.2f} ms")
    print(f"Effective FPS (wall): {eff_fps:.1f} Hz | Overrun >100ms: {overrun_pct:.1f}%")
    print("==========================================================")

    out_dir = os.path.join(PROJECT_DIR, "logs", "eval_a4")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"a4_unity_open_loop_{stamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["rep", "step", "sim_time_s", "segment", "action_idx", "step_latency_ms", "event", "deviation"])
        w.writeheader()
        w.writerows(step_rows)
    print(f"[CSV] Saved: {csv_path}")


if __name__ == "__main__":
    main()
