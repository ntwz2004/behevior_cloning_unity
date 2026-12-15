import argparse
import os
import sys
import torch

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

import unity_env
from unity_env import UnityCarEnv, VALID_DR_LEVELS, VALID_DR_MODES
from train_log import TrainingRecorder
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CheckpointCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


class StopOnConsistentLapCallback(BaseCallback):
    """Stop after the training policy completes consecutive full laps."""

    def __init__(self, required_consecutive_laps=3, save_path=None, verbose=1):
        super().__init__(verbose)
        self.required_consecutive_laps = required_consecutive_laps
        self.save_path = save_path
        self.consecutive_laps = 0
        self.total_laps = 0

    def _on_step(self):
        for info in self.locals.get("infos", []):
            event = info.get("event")
            if event == "lap_complete":
                self.total_laps += 1
                self.consecutive_laps += 1
                print(
                    "[Lap] Complete "
                    f"({self.consecutive_laps}/"
                    f"{self.required_consecutive_laps} consecutive, "
                    f"{self.total_laps} total)"
                )
                if self.consecutive_laps >= self.required_consecutive_laps:
                    if self.save_path:
                        self.model.save(self.save_path)
                        vec_env = self.model.get_vec_normalize_env()
                        if vec_env is not None:
                            vec_env.save(self.save_path + "_vecnormalize.pkl")
                        print(f"[Lap] Saved successful model: {self.save_path}.zip")
                    print("[Lap] Target reached. Stopping training.")
                    return False

            elif event in ("crash", "off_track", "timeout"):
                if self.consecutive_laps > 0:
                    print(f"[Lap] {event}: consecutive-lap count reset.")
                self.consecutive_laps = 0
        return True


class EpisodeLogCallback(BaseCallback):
    """ส่งข้อมูลทุก episode (จำนวน step, reward, จบแบบไหน, checkpoint ที่ผ่าน) ให้ TrainingRecorder"""

    def __init__(self, recorder, verbose=0):
        super().__init__(verbose)
        self.recorder = recorder
        self.checkpoints = 0
        self.deviation_sum = 0.0
        self.deviation_steps = 0

    def _on_step(self):
        for info in self.locals.get("infos", []):
            event = info.get("event")

            if event == "checkpoint":
                self.checkpoints += 1
            elif event == "driving" and "deviation" in info:
                self.deviation_sum += float(info["deviation"])
                self.deviation_steps += 1

            episode = info.get("episode")
            if episode is not None:
                mean_dev = self.deviation_sum / self.deviation_steps if self.deviation_steps else 0.0
                self.recorder.record_episode(
                    timestep=self.num_timesteps,
                    length=episode["l"],
                    reward=episode["r"],
                    event=event,
                    checkpoints=self.checkpoints,
                    mean_deviation=mean_dev,
                )
                self.checkpoints = 0
                self.deviation_sum = 0.0
                self.deviation_steps = 0

        return True


def parse_args():
    project_dir = os.path.abspath(os.path.join(SRC_DIR, ".."))
    rl_dir = os.path.join(project_dir, "models", "rl")

    parser = argparse.ArgumentParser(
        description="Resume PPO training with Ablation Switch (dr_mode / dr_level) and isolated output folders."
    )
    parser.add_argument(
        "--model",
        default=os.path.join(rl_dir, "ppo_none_s42", "ppo_none_s42_final.zip"),
        help="Path ของโมเดล .zip ที่ต้องการโหลดมาเทรนต่อ",
    )
    parser.add_argument(
        "--vecnorm",
        default="",
        help="Path ของไฟล์ _vecnormalize.pkl (ถ้าเว้นว่างจะเดาจากชื่อไฟล์ --model อัตโนมัติ)",
    )
    parser.add_argument(
        "--dr-mode",
        default="none",
        choices=VALID_DR_MODES,
        help="โหมด Domain Randomization: none, visual, dynamics, both (default: none)",
    )
    parser.add_argument(
        "--dr-level",
        default="medium",
        choices=VALID_DR_LEVELS,
        help="ช่วงความกว้างการสุ่ม DR: narrow, medium, wide (default: medium)",
    )
    parser.add_argument("--timesteps", type=int, default=1000000, help="Additional timesteps (default: 1000000)")
    parser.add_argument("--laps", type=int, default=10, help="Consecutive laps to stop early (default: 10)")
    parser.add_argument("--port", type=int, default=9091, help="Unity TCP port (default: 9091)")
    parser.add_argument("--run-name", default="", help="ชื่อโฟลเดอร์ผลลัพธ์ (เว้นว่างจะตั้งอัตโนมัติ)")
    return parser.parse_args()


def main():
    args = parse_args()
    project_dir = os.path.abspath(os.path.join(SRC_DIR, ".."))

    load_model_path = args.model
    if not os.path.isabs(load_model_path) and not os.path.exists(load_model_path):
        load_model_path = os.path.abspath(os.path.join(project_dir, load_model_path))

    if args.vecnorm:
        load_vecnorm_path = args.vecnorm
        if not os.path.isabs(load_vecnorm_path) and not os.path.exists(load_vecnorm_path):
            load_vecnorm_path = os.path.abspath(os.path.join(project_dir, load_vecnorm_path))
    else:
        base_no_ext = load_model_path[:-4] if load_model_path.lower().endswith(".zip") else load_model_path
        load_vecnorm_path = base_no_ext + "_vecnormalize.pkl"

    if args.run_name:
        run_tag = args.run_name
    elif args.dr_mode == "none":
        run_tag = "ppo_resumed_none"
    else:
        run_tag = f"ppo_resumed_{args.dr_mode}_{args.dr_level}"

    models_dir = os.path.join(project_dir, "models", "rl", run_tag)
    log_dir = os.path.join(project_dir, "logs", "rl", run_tag)
    os.makedirs(models_dir, exist_ok=True)
    os.makedirs(log_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Hardware] Running on: {device.upper()}")
    print(f"[Config] run={run_tag} | dr_mode={args.dr_mode} | dr_level={args.dr_level}")

    env = DummyVecEnv(
        [
            lambda: Monitor(
                UnityCarEnv(port=args.port, dr_mode=args.dr_mode, dr_level=args.dr_level),
                filename=os.path.join(log_dir, "monitor_resume.csv"),
            )
        ]
    )

    if os.path.exists(load_vecnorm_path):
        env = VecNormalize.load(load_vecnorm_path, env)
        env.training = True
        env.norm_reward = True
        print(f"[Info] Loaded VecNormalize stats from: {load_vecnorm_path}")
    else:
        raise FileNotFoundError(f"[Error] VecNormalize .pkl file not found at {load_vecnorm_path}!")

    if os.path.exists(load_model_path):
        model = PPO.load(load_model_path, env=env, device=device, tensorboard_log=log_dir)
        print(f"[Info] Successfully loaded model from: {load_model_path}")
    else:
        raise FileNotFoundError(f"[Error] Model .zip file not found at {load_model_path}!")

    recorder = TrainingRecorder(os.path.join(log_dir, "train_runs"), run_tag)
    episode_log_callback = EpisodeLogCallback(recorder)

    checkpoint_callback = CheckpointCallback(
        save_freq=100000,
        save_path=models_dir,
        name_prefix=run_tag,
        save_vecnormalize=True,
    )

    lap_save_base = os.path.join(models_dir, f"{run_tag}_lap_complete")
    lap_callback = StopOnConsistentLapCallback(
        required_consecutive_laps=args.laps,
        save_path=lap_save_base,
    )

    stop_reason = None
    print("Resuming RL Training...")
    print("Ctrl+C to stop and save model")

    try:
        model.learn(
            total_timesteps=args.timesteps,
            callback=[episode_log_callback, checkpoint_callback, lap_callback],
            reset_num_timesteps=False,
            tb_log_name="PPO",
        )
    except KeyboardInterrupt:
        stop_reason = "Interrupted by user (Ctrl+C)"
        print("\n[User Interrupted] Stopped...")
    except ConnectionRefusedError:
        stop_reason = "Error: cannot connect to Unity"
        print("\n[Connection Error] Can't connect to Unity")
        print("Open Unity Editor and press Play button in the Scene before running the train command")
    except TimeoutError:
        stop_reason = "Error: Unity did not respond (timeout)"
        print("\n[Timeout] Unity did not respond within 10 seconds")
        print("Check that Unity is still in Play mode and not paused or stuck")
    except ConnectionError as e:
        stop_reason = f"Error: connection lost ({e})"
        print(f"\n[Connection Error] {e}")
    except Exception as e:
        stop_reason = f"Error: {e}"
        print(f"\n [Error] {e}")
    finally:
        model_paths = {}

        if hasattr(model, "num_timesteps") and model.num_timesteps > 0:
            final_path = os.path.join(models_dir, f"{run_tag}_final")
            model.save(final_path)
            env.save(final_path + "_vecnormalize.pkl")
            model_paths["Final model"] = final_path + ".zip"
            print(f"[Done] Saved resumed model at: {final_path}.zip")

        lap_model = lap_save_base + ".zip"
        if os.path.isfile(lap_model):
            model_paths["Lap-complete model"] = lap_model

        if stop_reason is None:
            if lap_callback.consecutive_laps >= lap_callback.required_consecutive_laps:
                stop_reason = f"Target reached: {lap_callback.required_consecutive_laps} consecutive laps"
            else:
                stop_reason = f"Reached MAX_TRAINING_TIMESTEPS ({args.timesteps})"

        settings = {
            "run_tag": run_tag,
            "resumed_from": load_model_path,
            "vecnormalize_from": load_vecnorm_path,
            "device": device,
            "learning_rate": getattr(model, "learning_rate", None),
            "n_steps": getattr(model, "n_steps", None),
            "batch_size": getattr(model, "batch_size", None),
            "n_epochs": getattr(model, "n_epochs", None),
            "gamma": getattr(model, "gamma", None),
            "gae_lambda": getattr(model, "gae_lambda", None),
            "ent_coef": getattr(model, "ent_coef", None),
            "target_kl": getattr(model, "target_kl", None),
            "MAX_TRAINING_TIMESTEPS": args.timesteps,
            "action_space": f"Discrete({len(unity_env.ACTION_STEERING)}) {unity_env.ACTION_STEERING}",
            "dr_mode": args.dr_mode,
            "dr_level": args.dr_level if args.dr_mode != "none" else "none",
            "frame stack": 1,
            "required consecutive laps": lap_callback.required_consecutive_laps,
        }
        for name in (
            "OBS_WIDTH", "OBS_HEIGHT", "MAX_EPISODE_STEPS", "THROTTLE", "REWARD_DRIVING",
            "STEERING_PENALTY", "REWARD_CHECKPOINT", "REWARD_CRASH", "REWARD_LAP_COMPLETE",
        ):
            if hasattr(unity_env, name):
                settings[f"unity_env.{name}"] = getattr(unity_env, name)

        if args.dr_mode in ("visual", "both"):
            for k, v in unity_env.VISUAL_DR_PRESETS[args.dr_level].items():
                settings[f"visual_dr.{k}"] = str(v)
        if args.dr_mode in ("dynamics", "both"):
            for k, v in unity_env.DYNAMICS_DR_PRESETS[args.dr_level].items():
                settings[f"dynamics_dr.{k}"] = str(v)

        try:
            path = recorder.save_excel(
                getattr(model, "num_timesteps", 0), stop_reason, settings, model_paths
            )
            print(
                f"[Training] {getattr(model, 'num_timesteps', 0)} timesteps | "
                f"{len(recorder.rows)} episodes | {stop_reason}"
            )
            if path:
                print(f"[Excel] Saved: {os.path.abspath(path)}")
        except Exception as exc:
            recorder.close_csv()
            print(f"[Excel] Could not save log: {exc} (episodes are in {recorder.csv_path})")

        env.close()


if __name__ == "__main__":
    main()
