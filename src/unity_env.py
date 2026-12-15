from collections import deque
import os
import socket
import struct

import cv2
import gymnasium as gym
import numpy as np
from gymnasium import spaces


OBS_HEIGHT = 100                # ต้องตรงกับ FrameHeight ฝั่ง Unity
OBS_WIDTH = 120                 # ต้องตรงกับ FrameWidth ฝั่ง Unity

# Quantized discrete actions ตรงกับ BC / DAgger:
#   0 = forward (0.0), 1 = left (-1.0), 2 = right (+1.0)
ACTION_STEERING = (0.0, -1.0, 1.0)

# 1 step = fixedStepsPerAction physics step ใน Unity (ค่าเริ่มต้น 5 x 0.02s = 0.1 วินาที = 10 Hz)

MAX_EPISODE_STEPS = 800         # ปรับลดลงตามความเหมาะสมเพื่อไม่ให้รถรอนานตอนติดขอบ
THROTTLE = 0.4

REWARD_DRIVING = 0.05           # reward พื้นฐานต่อ step
STEERING_PENALTY = 0.02         # โทษการหักพวงมาลัย
REWARD_CHECKPOINT = 15.0
REWARD_CRASH = -15.0
REWARD_LAP_COMPLETE = 50.0

VERBOSE_CHECKPOINT = False      # True = print ทุก checkpoint
VERBOSE_EPISODE_END = True      # True = print ตอนจบ episode

# ------------------------------------------------------------------
# Ablation Switch & Domain Randomization Presets (B1 / RQ2)
#   dr_mode : "none" | "visual" | "dynamics" | "both"
#   dr_level: "narrow" | "medium" | "wide"
# สุ่มพารามิเตอร์หลักต่อ episode (ให้สภาพแวดล้อมคงที่ภายในรอบ) + noise ราย step
# ------------------------------------------------------------------
VALID_DR_MODES = ("none", "visual", "dynamics", "both")
VALID_DR_LEVELS = ("narrow", "medium", "wide")

VISUAL_DR_PRESETS = {
    "narrow": {
        "contrast": (0.85, 1.15),
        "brightness": (-15.0, 15.0),
        "step_brightness_jitter": 3.0,
        "channel_gain": (0.92, 1.08),
        "hue_shift": (-5, 5),               # OpenCV Hue scale (0..179)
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
        "step_brightness_jitter": 6.0,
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
        "step_brightness_jitter": 10.0,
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

DYNAMICS_DR_PRESETS = {
    "narrow": {
        "speed_scale": (0.90, 1.10),        # จำลองแบตตก / แรงขับมอเตอร์ ±10%
        "turn_scale": (0.90, 1.10),         # จำลอง steering gain / แรงเสียดทาน ±10%
        "steer_bias": (-0.04, 0.04),        # จำลองมอเตอร์ซ้าย-ขวาไม่สมดุลเล็กน้อย
        "steer_noise_std": 0.02,            # สัญญาณรบกวนการเลี้ยวราย step
        "delay_steps": (0, 1),              # จำลองความหน่วง 0–1 step (0–100 ms)
    },
    "medium": {
        "speed_scale": (0.80, 1.20),        # ±20%
        "turn_scale": (0.80, 1.20),         # ±20%
        "steer_bias": (-0.08, 0.08),
        "steer_noise_std": 0.04,
        "delay_steps": (0, 2),              # 0–2 steps (0–200 ms)
    },
    "wide": {
        "speed_scale": (0.70, 1.30),        # ±30%
        "turn_scale": (0.65, 1.35),         # ±35% (ต้องใช้ CarAgent.cs ที่มี maxSteeringMagnitude >= 1.5)
        "steer_bias": (-0.12, 0.12),
        "steer_noise_std": 0.07,
        "delay_steps": (1, 3),              # 1–3 steps (100–300 ms)
    },
}


class UnityCarEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"]}

    STATUS_SAFE = 0
    STATUS_CRASH = 1        # Obstacle collision
    STATUS_CHECKPOINT = 2
    STATUS_LAP_COMPLETE = 3
    STATUS_OFFTRACK = 4     # Off-track departure / fell off map

    def __init__(
        self,
        host="127.0.0.1",
        port=9091,
        dr_mode=None,
        dr_level="medium",
        domain_randomization=False,
    ):
        super().__init__()

        # รองรับพารามิเตอร์เดิม domain_randomization=True/False เพื่อไม่ให้สคริปต์เก่าพัง
        if dr_mode is None:
            dr_mode = "visual" if domain_randomization else "none"
        dr_mode = str(dr_mode).lower()
        dr_level = str(dr_level).lower()

        if dr_mode not in VALID_DR_MODES:
            raise ValueError(f"Invalid dr_mode={dr_mode!r}. Expected one of {VALID_DR_MODES}")
        if dr_level not in VALID_DR_LEVELS:
            raise ValueError(f"Invalid dr_level={dr_level!r}. Expected one of {VALID_DR_LEVELS}")

        self.host = host
        self.port = port
        self.dr_mode = dr_mode
        self.dr_level = dr_level
        self.use_visual_dr = dr_mode in ("visual", "both")
        self.use_dynamics_dr = dr_mode in ("dynamics", "both")
        self.domain_randomization = dr_mode != "none"

        self._visual_dr_cfg = VISUAL_DR_PRESETS[dr_level]
        self._dynamics_dr_cfg = DYNAMICS_DR_PRESETS[dr_level]
        self._visual_params = None
        self._dynamics_params = None
        self._action_delay_queue = deque()

        self.steps = 0
        self.sock = None

        self.debug_image_saved = False
        project_dir = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
        debug_images_dir = os.path.join(project_dir, "images", "debug")
        os.makedirs(debug_images_dir, exist_ok=True)
        self.debug_image_path = os.path.join(debug_images_dir, "ai_vision.jpg")

        # Quantized steering output: 0=forward (0.0), 1=left (-1.0), 2=right (+1.0)
        self.action_space = spaces.Discrete(len(ACTION_STEERING))

        self.observation_space = spaces.Box(
            low=0,
            high=255,
            shape=(OBS_HEIGHT, OBS_WIDTH, 3),
            dtype=np.uint8,
        )

    def _blank_frame(self):
        return np.zeros((OBS_HEIGHT, OBS_WIDTH, 3), dtype=np.uint8)

    def _connect(self):
        if self.sock is None:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(10)
            sock.connect((self.host, self.port))
            self.sock = sock
            print(f"[Unity] Connected to {self.host}:{self.port}")

    def _recvall(self, count):
        data = bytearray()
        while len(data) < count:
            packet = self.sock.recv(count - len(data))
            if not packet:
                return None
            data.extend(packet)
        return bytes(data)

    def _receive_state(self):
        # 1. รับ Status (1 byte)
        hit_data = self._recvall(1)
        if hit_data is None:
            raise ConnectionError("[Unity] Cannot receive hit status (connection closed)")
        hit = int(hit_data[0])

        # 2. รับ Raycast DistLeft, DistRight และเวลาจำลอง SimTime (12 bytes: 3 floats)
        meta_data = self._recvall(12)
        if meta_data is None:
            raise ConnectionError("[Unity] Cannot receive raycast/time data")

        dist_left, dist_right, sim_time = struct.unpack("<fff", meta_data)

        # 3. รับขนาดความยาวข้อมูลภาพ (4 bytes)
        frame_len_data = self._recvall(4)
        if frame_len_data is None:
            raise ConnectionError("[Unity] Cannot receive frame size (connection closed)")
        frame_len = struct.unpack("<I", frame_len_data)[0]

        if frame_len == 0:
            print("[Unity] Warning: received empty camera frame")
            return self._blank_frame(), hit, dist_left, dist_right, sim_time

        # 4. รับข้อมูลภาพ
        frame_data = self._recvall(frame_len)
        if frame_data is None:
            raise ConnectionError("[Unity] Cannot receive complete camera frame")

        frame = cv2.imdecode(
            np.frombuffer(frame_data, dtype=np.uint8),
            cv2.IMREAD_COLOR,
        )

        if frame is None:
            print("[Unity] Cannot decode JPEG camera frame")
            return self._blank_frame(), hit, dist_left, dist_right, sim_time

        if frame.shape[:2] != (OBS_HEIGHT, OBS_WIDTH):
            frame = cv2.resize(
                frame, (OBS_WIDTH, OBS_HEIGHT), interpolation=cv2.INTER_AREA
            )

        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), hit, dist_left, dist_right, sim_time

    # ------------------------------------------------------------------
    # Visual Domain Randomization
    # ------------------------------------------------------------------
    def _sample_visual_dr_params(self):
        """สุ่มพารามิเตอร์ Visual DR ใหม่ทุกต้น episode"""
        rng = getattr(self, "np_random", None) or np.random.default_rng()
        cfg = self._visual_dr_cfg

        yy, xx = np.mgrid[0:OBS_HEIGHT, 0:OBS_WIDTH]

        shadow_mask = None
        if rng.random() < cfg["shadow_prob"]:
            # สร้างเงาแบบครึ่งระนาบสุ่มมุม (จำลองเงาไฟ/เงาตึกพาดสนาม)
            x1, y1 = rng.uniform(0, OBS_WIDTH), rng.uniform(0, OBS_HEIGHT)
            angle = rng.uniform(0, 2.0 * np.pi)
            side = (xx - x1) * np.cos(angle) + (yy - y1) * np.sin(angle)
            darkness = float(rng.uniform(*cfg["shadow_darkness"]))
            blend = np.clip(side / 10.0 + 0.5, 0.0, 1.0)
            shadow_mask = (darkness + (1.0 - darkness) * blend).astype(np.float32)[..., None]

        glare_map = None
        if rng.random() < cfg["glare_prob"]:
            # จำลองแสงสะท้อนไฟเพดานบนพื้นกระเบื้อง (Gaussian specular spot)
            gx = rng.uniform(OBS_WIDTH * 0.1, OBS_WIDTH * 0.9)
            gy = rng.uniform(OBS_HEIGHT * 0.25, OBS_HEIGHT * 0.95)
            sigma_x = rng.uniform(8.0, 28.0)
            sigma_y = rng.uniform(6.0, 22.0)
            intensity = float(rng.uniform(*cfg["glare_intensity"]))
            gauss = np.exp(-(((xx - gx) ** 2) / (2.0 * sigma_x ** 2) + ((yy - gy) ** 2) / (2.0 * sigma_y ** 2)))
            glare_map = (intensity * gauss).astype(np.float32)[..., None]

        self._visual_params = {
            "contrast": float(rng.uniform(*cfg["contrast"])),
            "brightness": float(rng.uniform(*cfg["brightness"])),
            "channel_gain": rng.uniform(*cfg["channel_gain"], size=(1, 1, 3)).astype(np.float32),
            "hue_shift": int(rng.integers(cfg["hue_shift"][0], cfg["hue_shift"][1] + 1)),
            "sat_scale": float(rng.uniform(*cfg["sat_scale"])),
            "apply_blur": bool(rng.random() < cfg["blur_prob"]),
            "noise_std": float(rng.uniform(*cfg["noise_std"])),
            "shadow_mask": shadow_mask,
            "glare_map": glare_map,
        }

    def _apply_visual_dr(self, observation):
        """สุ่มสภาพแสง สี ความคมชัด เงา แสงสะท้อน และ noise บนภาพ RGB ขนาด (OBS_HEIGHT, OBS_WIDTH, 3)"""
        if not self.use_visual_dr:
            return observation

        if self._visual_params is None:
            self._sample_visual_dr_params()

        rng = getattr(self, "np_random", None) or np.random.default_rng()
        cfg = self._visual_dr_cfg
        p = self._visual_params

        # 1. ปรับ Hue / Saturation
        hsv = cv2.cvtColor(observation, cv2.COLOR_RGB2HSV)
        h = (hsv[:, :, 0].astype(np.int16) + p["hue_shift"]) % 180
        s = np.clip(hsv[:, :, 1].astype(np.float32) * p["sat_scale"], 0, 255)
        hsv[:, :, 0] = h.astype(np.uint8)
        hsv[:, :, 1] = s.astype(np.uint8)
        img = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB).astype(np.float32)

        # 2. ปรับ White-balance (per-channel gain), Contrast และ Brightness (+ jitter ราย step)
        step_jitter = float(rng.uniform(-cfg["step_brightness_jitter"], cfg["step_brightness_jitter"]))
        img = (img - 127.5) * p["contrast"] + 127.5 + p["brightness"] + step_jitter
        img = img * p["channel_gain"]

        # 3. ใส่เงาพาดสนาม และแสงสะท้อนบนพื้นกระเบื้อง
        if p["shadow_mask"] is not None:
            img = img * p["shadow_mask"]
        if p["glare_map"] is not None:
            img = img + p["glare_map"]

        # 4. ใส่ Gaussian sensor noise ราย step
        if rng.random() < cfg["noise_prob"]:
            noise = rng.normal(0.0, p["noise_std"], size=img.shape).astype(np.float32)
            img = img + noise

        img = np.clip(img, 0, 255).astype(np.uint8)

        # 5. เบลอเล็กน้อยจำลองโฟกัส/การสั่นของกล้อง
        if p["apply_blur"]:
            img = cv2.GaussianBlur(img, (3, 3), 0)

        return img

    # ------------------------------------------------------------------
    # Dynamics Domain Randomization
    # ------------------------------------------------------------------
    def _sample_dynamics_dr_params(self):
        """สุ่มพารามิเตอร์พลวัตและความหน่วงใหม่ทุกต้น episode"""
        rng = getattr(self, "np_random", None) or np.random.default_rng()
        cfg = self._dynamics_dr_cfg

        delay_low, delay_high = cfg["delay_steps"]
        delay_steps = int(rng.integers(delay_low, delay_high + 1))

        self._dynamics_params = {
            "speed_scale": float(rng.uniform(*cfg["speed_scale"])),
            "turn_scale": float(rng.uniform(*cfg["turn_scale"])),
            "steer_bias": float(rng.uniform(*cfg["steer_bias"])),
            "steer_noise_std": float(cfg["steer_noise_std"]),
            "delay_steps": delay_steps,
        }
        # เตรียมคิวความหน่วงด้วยคำสั่งตรงเริ่มต้น (0.0, THROTTLE * speed_scale)
        init_throttle = float(np.clip(THROTTLE * self._dynamics_params["speed_scale"], 0.05, 1.0))
        self._action_delay_queue = deque([(0.0, init_throttle)] * delay_steps)

    def _apply_dynamics_dr(self, raw_steering):
        """แปลงคำสั่งเลี้ยว/ความเร็วตาม Dynamics DR (steering gain, bias, noise, speed, action delay)"""
        if not self.use_dynamics_dr:
            return raw_steering, THROTTLE

        if self._dynamics_params is None:
            self._sample_dynamics_dr_params()

        rng = getattr(self, "np_random", None) or np.random.default_rng()
        p = self._dynamics_params

        noise = float(rng.normal(0.0, p["steer_noise_std"])) if p["steer_noise_std"] > 0.0 else 0.0
        eff_steering = raw_steering * p["turn_scale"] + p["steer_bias"] + noise
        eff_steering = float(np.clip(eff_steering, -1.5, 1.5))
        eff_throttle = float(np.clip(THROTTLE * p["speed_scale"], 0.05, 1.0))

        if p["delay_steps"] > 0:
            self._action_delay_queue.append((eff_steering, eff_throttle))
            return self._action_delay_queue.popleft()

        return eff_steering, eff_throttle

    def _save_debug_image_once(self, observation):
        if self.debug_image_saved:
            return

        image_bgr = cv2.cvtColor(observation, cv2.COLOR_RGB2BGR)
        saved = cv2.imwrite(self.debug_image_path, image_bgr)

        if saved:
            self.debug_image_saved = True
            print(f"[Debug] Saved camera image: {self.debug_image_path}")
        else:
            print(f"[Debug] Cannot save image: {self.debug_image_path}")

    # ------------------------------------------------------------------
    # Gym API
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self._connect()
        self.steps = 0

        if self.use_visual_dr:
            self._sample_visual_dr_params()
        else:
            self._visual_params = None

        if self.use_dynamics_dr:
            self._sample_dynamics_dr_params()
        else:
            self._dynamics_params = None
            self._action_delay_queue.clear()

        self.sock.sendall(b"RESET\n")

        observation, _, _, _, _ = self._receive_state()
        observation = self._apply_visual_dr(observation)

        self._save_debug_image_once(observation)

        return observation, {}

    def step(self, action):
        action_idx = int(np.asarray(action).reshape(-1)[0])
        raw_steering = float(ACTION_STEERING[action_idx])
        eff_steering, eff_throttle = self._apply_dynamics_dr(raw_steering)
        self.steps += 1

        command = f"{eff_steering:.3f},{eff_throttle:.3f}\n".encode("utf-8")
        self.sock.sendall(command)

        observation, hit, dist_left, dist_right, sim_time = self._receive_state()
        observation = self._apply_visual_dr(observation)

        terminated = False
        truncated = False
        lane_deviation = 0.0

        if hit == self.STATUS_CRASH:
            reward = REWARD_CRASH
            terminated = True
            event = "crash"

        elif hit == self.STATUS_OFFTRACK:
            reward = REWARD_CRASH
            terminated = True
            event = "off_track"

        elif hit == self.STATUS_LAP_COMPLETE:
            reward = REWARD_LAP_COMPLETE
            terminated = True
            event = "lap_complete"

        elif hit == self.STATUS_CHECKPOINT:
            reward = REWARD_CHECKPOINT
            event = "checkpoint"

        else:
            lane_deviation = abs(dist_left - dist_right)
            center_bonus = np.exp(-1.5 * lane_deviation)
            reward = REWARD_DRIVING + (0.5 * center_bonus) - (STEERING_PENALTY * abs(raw_steering))
            event = "driving"

        if not terminated and self.steps >= MAX_EPISODE_STEPS:
            truncated = True
            event = "timeout"

        if VERBOSE_EPISODE_END:
            if terminated or truncated:
                print(f"[Episode End] {event.upper()} | step={self.steps} | reward={reward:.2f}")

        if VERBOSE_CHECKPOINT and event == "checkpoint":
            print(f"[Route] Correct checkpoint | step={self.steps} | reward={reward:.2f}")

        info = {
            "event": event,
            "deviation": lane_deviation,
            "sim_time": float(sim_time),
            "dr_mode": self.dr_mode,
            "dr_level": self.dr_level,
        }

        return observation, reward, terminated, truncated, info

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None
