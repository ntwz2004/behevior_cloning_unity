"""
A4 (Raspberry Pi Side): End-to-End Latency Benchmark + Standardized Open-Loop Steering Sequence.
Copy this file into behevior_cloning_raspi/src/benchmark_a4_pi.py.

Mode 1 — End-to-End Latency (capture -> preprocess -> inference -> PWM) over 500 steps:
  python src/benchmark_a4_pi.py --mode latency --type bc --model models/bc_model.pth --steps 500 --dry-run
  python src/benchmark_a4_pi.py --mode latency --type rl --model models/ppo_none_s42_lap_complete.zip --steps 500 --dry-run

Mode 2 — Standardized Open-Loop Steering Sequence (matches eval_dynamics_unity.py step-for-step):
  [straight 1.5s -> left 1.5s -> straight 1.0s -> right 1.5s] x 5 reps at 10 Hz
  python src/benchmark_a4_pi.py --mode dynamics --reps 5
"""

import argparse
import csv
from datetime import datetime
import os
import sys
import time

import numpy as np

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.abspath(os.path.join(SRC_DIR, ".."))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import car_config as car

# Exact same A4 sequence as eval_dynamics_unity.py (55 steps = 5.5s at 10 Hz)
A4_SEGMENTS = [
    ("straight_1", 0.0, 15),   # 1.5 s
    ("left_turn", -1.0, 15),   # 1.5 s
    ("straight_2", 0.0, 10),   # 1.0 s
    ("right_turn", 1.0, 15),   # 1.5 s
]

CLASS_STEERING = {0: 0.0, 1: -1.0, 2: 1.0}


def load_policy(model_type, model_path):
    if model_type in ("bc", "dagger"):
        import torch
        from model import NvidiaCNN

        model = NvidiaCNN()
        model.load_state_dict(torch.load(model_path, map_location="cpu"))
        model.eval()

        def act(obs_bgr):
            with torch.no_grad():
                t = torch.from_numpy(obs_bgr.transpose((2, 0, 1)).copy()).float().div(255.0).unsqueeze(0)
                return CLASS_STEERING[int(torch.argmax(model(t), dim=1).item())]

        return act, False  # rgb=False (BGR)
    else:
        from gymnasium import spaces
        from stable_baselines3 import PPO

        try:
            model = PPO.load(model_path, device="cpu")
        except Exception:
            model = PPO.load(
                model_path,
                device="cpu",
                custom_objects={"learning_rate": 0.0, "lr_schedule": lambda _: 0.0, "clip_range": lambda _: 0.0},
            )
        is_discrete = isinstance(model.action_space, spaces.Discrete)

        def act(obs_rgb):
            action, _ = model.predict(obs_rgb, deterministic=True)
            v = np.asarray(action).reshape(-1)[0]
            return CLASS_STEERING[int(v)] if is_discrete else float(np.clip(v, -1.0, 1.0))

        return act, True  # rgb=True (RGB)


def run_latency_benchmark(args):
    if not args.model:
        raise ValueError("--model is required for --mode latency")

    act_fn, use_rgb = load_policy(args.type, args.model)
    cam = car.open_camera()
    if not args.dry_run:
        car.setup_gpio()

    rows = []
    timer = car.LoopTimer(car.CONTROL_PERIOD)

    print(f"[A4 Latency] type={args.type} | model={os.path.basename(args.model)} | steps={args.steps} | dry_run={args.dry_run}")
    t_start_all = time.monotonic()
    try:
        timer.reset()
        for step in range(1, args.steps + 1):
            t0 = time.monotonic()
            raw = cam.capture_array()
            t1 = time.monotonic()

            obs = car.prepare_observation(raw, car.OBS_WIDTH, car.OBS_HEIGHT, rgb=use_rgb)
            t2 = time.monotonic()

            steering = act_fn(obs)
            t3 = time.monotonic()

            if not args.dry_run:
                car.drive_from_steering(steering)
            else:
                car.compute_wheel_pwms(steering)
            t4 = time.monotonic()

            rows.append({
                "step": step,
                "t_capture_ms": round((t1 - t0) * 1000.0, 3),
                "t_preprocess_ms": round((t2 - t1) * 1000.0, 3),
                "t_infer_ms": round((t3 - t2) * 1000.0, 3),
                "t_pwm_ms": round((t4 - t3) * 1000.0, 3),
                "total_e2e_ms": round((t4 - t0) * 1000.0, 3),
                "steering": round(steering, 3),
            })
            timer.sleep()
    finally:
        cam.stop()
        if not args.dry_run:
            car.cleanup_gpio()

    wall = time.monotonic() - t_start_all
    e2e = np.array([r["total_e2e_ms"] for r in rows])
    cap = np.array([r["t_capture_ms"] for r in rows])
    pre = np.array([r["t_preprocess_ms"] for r in rows])
    inf = np.array([r["t_infer_ms"] for r in rows])
    pwm = np.array([r["t_pwm_ms"] for r in rows])

    print("\n================ A4 PI END-TO-END LATENCY ================")
    print(f"Steps: {len(rows)} | Effective FPS: {len(rows)/max(wall,1e-6):.2f} Hz | Overruns (>100ms): {timer.overruns} ({timer.overruns/max(1,len(rows))*100:.1f}%)")
    print(f"Median Breakdown (ms): capture={np.median(cap):.2f} | pre={np.median(pre):.2f} | infer={np.median(inf):.2f} | pwm={np.median(pwm):.2f}")
    print(f"Total E2E Latency:     Median={np.median(e2e):.2f} ms | P95={np.percentile(e2e,95):.2f} ms | Max={np.max(e2e):.2f} ms")
    print("==========================================================")

    out_dir = os.path.join(PROJECT_ROOT, "logs", "eval_a4")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(out_dir, f"a4_pi_latency_{args.type}_{stamp}.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"[CSV] Saved: {csv_path}")


def run_open_loop_dynamics(args):
    car.setup_gpio()
    timer = car.LoopTimer(car.CONTROL_PERIOD)
    print(f"[A4 Dynamics] Standardized 5.5s sequence x {args.reps} reps (BASE={car.BASE_SPEED}, DIFF={car.MAX_DIFF}, MIN={car.MIN_WHEEL_SPEED})")
    try:
        for rep in range(1, args.reps + 1):
            input(f"\nPlace car on start mark for Rep {rep}/{args.reps}, start overhead video, then press Enter...")
            print("Starting in 3s...")
            time.sleep(3.0)
            timer.reset()
            for seg_name, steering, count in A4_SEGMENTS:
                print(f"  -> {seg_name:<11} (s={steering:+.1f}, {count*0.1:.1f}s)")
                for _ in range(count):
                    car.drive_from_steering(steering)
                    timer.sleep()
            car.stop()
            print(f"Rep {rep}/{args.reps} complete. Measure final pose / video now.")
    except KeyboardInterrupt:
        print("\nInterrupted!")
    finally:
        car.cleanup_gpio()
        print("[A4 Dynamics] Motors stopped and GPIO cleaned up.")


def main():
    parser = argparse.ArgumentParser(description="A4 Raspberry Pi Latency & Open-loop Dynamics Benchmark.")
    parser.add_argument("--mode", required=True, choices=("latency", "dynamics"))
    parser.add_argument("--type", default="bc", choices=("bc", "dagger", "rl"))
    parser.add_argument("--model", default="", help="Model path (.pth or .zip) for --mode latency")
    parser.add_argument("--steps", type=int, default=500, help="Steps for latency test (default: 500)")
    parser.add_argument("--reps", type=int, default=5, help="Repetitions for dynamics sequence (default: 5)")
    parser.add_argument("--dry-run", action="store_true", help="Do not spin motors during latency test")
    args = parser.parse_args()

    if args.mode == "latency":
        run_latency_benchmark(args)
    else:
        run_open_loop_dynamics(args)


if __name__ == "__main__":
    main()
