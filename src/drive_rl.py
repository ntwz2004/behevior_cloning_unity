import argparse
import os
import sys
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from unity_env import UnityCarEnv

PROJECT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))
DEFAULT_MODEL_PATH = os.path.join(PROJECT_DIR, "models", "rl", "ppo_none_s42", "ppo_none_s42_lap_complete.zip")


def main():
    parser = argparse.ArgumentParser(description="Test a trained PPO model in Unity (port 9091, DR disabled).")
    parser.add_argument("--model", default=DEFAULT_MODEL_PATH, help="Path ของไฟล์โมเดล PPO (.zip)")
    parser.add_argument("--port", type=int, default=9091, help="Unity TCP port (default: 9091)")
    args = parser.parse_args()

    model_path = args.model
    if not os.path.isabs(model_path) and not os.path.exists(model_path):
        model_path = os.path.abspath(os.path.join(PROJECT_DIR, model_path))

    # ปิด DR ตอนทดสอบขับเพื่อให้โมเดลเห็นสภาพจริงจาก Unity
    env = DummyVecEnv([lambda: UnityCarEnv(port=args.port, dr_mode="none")])
    model = PPO.load(model_path)
    print(f"[Info] Model loaded from {model_path}. Starting inference...")
    obs = env.reset()

    try:
        while True:
            action, _states = model.predict(obs, deterministic=True)
            obs, rewards, dones, infos = env.step(action)
    except KeyboardInterrupt:
        print("\n[Stop] User stopped the driving script.")
    finally:
        env.close()


if __name__ == "__main__":
    main()
