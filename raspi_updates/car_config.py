"""
Updated car_config.py for Raspberry Pi (behevior_cloning_raspi/src/car_config.py).

Key Phase-0 Sim-to-Real fixes included:
  1. Non-clipping motor mixing defaults:
       BASE_SPEED = 30.0, MAX_DIFF = 20.0, MIN_WHEEL_SPEED = 10.0
       -> Straight: L=30%, R=30% (avg=30%)
       -> Full turn: inner=10%, outer=50% (avg=30% — constant linear speed!)
  2. Picamera2 Auto-Exposure & Auto-White-Balance locking (CPE03 Section 2.7.4):
       Run `python src/car_config.py probe-camera` in your lab lighting to read optimal values,
       then set EXPOSURE_TIME_US / ANALOGUE_GAIN / COLOUR_GAINS and LOCK_CAMERA_EXPOSURE = True.
  3. Compatible with existing web_control.py, drive_dagger.py, drive_rl.py, and new benchmark_a4_pi.py / eval_pi.py.
"""

import sys
import time
import cv2
import numpy as np

try:
    import RPi.GPIO as GPIO
except ImportError:
    GPIO = None

try:
    from picamera2 import Picamera2
except ImportError:
    Picamera2 = None


# ======================================================================
# 1. Hardware & Control Parameters (Locked for Sim-to-Real Phase 0)
# ======================================================================
IN1, IN2, IN3, IN4 = 24, 23, 27, 22  # BCM pin numbers (L298N)
ENA, ENB = 12, 13
PWM_FREQUENCY = 100                  # Hz

# Non-clipping differential drive parameters (average speed stays constant at 30.0%)
BASE_SPEED = 30.0
MAX_DIFF = 20.0
LEFT_TRIM = 1.0
RIGHT_TRIM = 1.0
MIN_WHEEL_SPEED = 10.0
MAX_WHEEL_SPEED = 100.0

# 10 Hz control loop (matches Unity fixedStepsPerAction=5 x 0.02s = 0.1s)
CONTROL_PERIOD = 0.1

DISCRETE_STEERING = {
    "forward": 0.0,
    "left": -1.0,
    "right": 1.0,
}

# Camera parameters
CAPTURE_SIZE = (640, 480)
CAMERA_FORMAT = "RGB888"  # Picamera2 delivers BGR byte order under RGB888
OBS_WIDTH = 120
OBS_HEIGHT = 100

# Camera Exposure / White Balance Lock (CPE03 Section 2.7.4)
# 1. Run `python src/car_config.py probe-camera` inside your test room.
# 2. Copy the printed ExposureTime / AnalogueGain / ColourGains below and set LOCK_CAMERA_EXPOSURE = True.
LOCK_CAMERA_EXPOSURE = False
EXPOSURE_TIME_US = 20000          # microseconds (e.g. 15000 - 30000)
ANALOGUE_GAIN = 2.0               # sensor gain (e.g. 1.0 - 4.0)
COLOUR_GAINS = (1.5, 1.5)         # (RedGain, BlueGain)

_pwm_left = None
_pwm_right = None


# ======================================================================
# 2. GPIO / Motor Control
# ======================================================================
def setup_gpio():
    global _pwm_left, _pwm_right
    if GPIO is None:
        raise RuntimeError("RPi.GPIO is not available on this machine.")

    if BASE_SPEED - MAX_DIFF < MIN_WHEEL_SPEED:
        print(
            f"[Warning] BASE_SPEED ({BASE_SPEED}) - MAX_DIFF ({MAX_DIFF}) < MIN_WHEEL_SPEED ({MIN_WHEEL_SPEED}): "
            "inner wheel will clip during full turns and raise average speed!"
        )

    GPIO.setwarnings(False)
    GPIO.setmode(GPIO.BCM)
    for pin in (IN1, IN2, IN3, IN4, ENA, ENB):
        GPIO.setup(pin, GPIO.OUT)
        GPIO.output(pin, GPIO.LOW)

    _pwm_left = GPIO.PWM(ENA, PWM_FREQUENCY)
    _pwm_right = GPIO.PWM(ENB, PWM_FREQUENCY)
    _pwm_left.start(0)
    _pwm_right.start(0)


def compute_wheel_pwms(steering, base_speed=None, max_diff=None, left_trim=None, right_trim=None):
    b = BASE_SPEED if base_speed is None else float(base_speed)
    d = MAX_DIFF if max_diff is None else float(max_diff)
    lt = LEFT_TRIM if left_trim is None else float(left_trim)
    rt = RIGHT_TRIM if right_trim is None else float(right_trim)

    s = float(np.clip(steering, -1.0, 1.0))
    left = float(np.clip((b + d * s) * lt, MIN_WHEEL_SPEED, MAX_WHEEL_SPEED))
    right = float(np.clip((b - d * s) * rt, MIN_WHEEL_SPEED, MAX_WHEEL_SPEED))
    return left, right


def drive_from_steering(steering, base_speed=None, max_diff=None, left_trim=None, right_trim=None):
    if GPIO is None or _pwm_left is None or _pwm_right is None:
        return 0.0, 0.0

    left, right = compute_wheel_pwms(steering, base_speed, max_diff, left_trim, right_trim)
    GPIO.output(IN1, GPIO.HIGH)
    GPIO.output(IN2, GPIO.LOW)
    GPIO.output(IN3, GPIO.HIGH)
    GPIO.output(IN4, GPIO.LOW)
    _pwm_left.ChangeDutyCycle(left)
    _pwm_right.ChangeDutyCycle(right)
    return left, right


def drive_reverse(speed=None):
    if GPIO is None or _pwm_left is None or _pwm_right is None:
        return 0.0, 0.0

    spd = float(np.clip(BASE_SPEED if speed is None else speed, MIN_WHEEL_SPEED, MAX_WHEEL_SPEED))
    left = float(np.clip(spd * LEFT_TRIM, MIN_WHEEL_SPEED, MAX_WHEEL_SPEED))
    right = float(np.clip(spd * RIGHT_TRIM, MIN_WHEEL_SPEED, MAX_WHEEL_SPEED))
    GPIO.output(IN1, GPIO.LOW)
    GPIO.output(IN2, GPIO.HIGH)
    GPIO.output(IN3, GPIO.LOW)
    GPIO.output(IN4, GPIO.HIGH)
    _pwm_left.ChangeDutyCycle(left)
    _pwm_right.ChangeDutyCycle(right)
    return left, right


def stop():
    if GPIO is None:
        return
    if _pwm_left is not None:
        _pwm_left.ChangeDutyCycle(0)
    if _pwm_right is not None:
        _pwm_right.ChangeDutyCycle(0)
    for pin in (IN1, IN2, IN3, IN4):
        GPIO.output(pin, GPIO.LOW)


def cleanup_gpio():
    global _pwm_left, _pwm_right
    stop()
    if _pwm_left is not None:
        _pwm_left.stop()
        _pwm_left = None
    if _pwm_right is not None:
        _pwm_right.stop()
        _pwm_right = None
    if GPIO is not None:
        GPIO.cleanup()


# ======================================================================
# 3. Camera & Observation Preprocessing
# ======================================================================
def open_camera(lock_exposure=None):
    if Picamera2 is None:
        raise RuntimeError("picamera2 is not available on this machine.")

    cam = Picamera2()
    cfg = cam.create_preview_configuration(main={"size": CAPTURE_SIZE, "format": CAMERA_FORMAT})
    cam.configure(cfg)
    cam.start()
    time.sleep(0.5)

    should_lock = LOCK_CAMERA_EXPOSURE if lock_exposure is None else bool(lock_exposure)
    if should_lock:
        cam.set_controls({
            "AeEnable": False,
            "AwbEnable": False,
            "ExposureTime": int(EXPOSURE_TIME_US),
            "AnalogueGain": float(ANALOGUE_GAIN),
            "ColourGains": tuple(COLOUR_GAINS),
        })
        time.sleep(0.3)
        print(
            f"[Camera] Locked AE/AWB: ExposureTime={EXPOSURE_TIME_US}us, "
            f"AnalogueGain={ANALOGUE_GAIN}, ColourGains={COLOUR_GAINS}"
        )
    else:
        print("[Camera] Auto-Exposure/AWB active (run `python src/car_config.py probe-camera` to lock values).")

    return cam


def prepare_observation(frame, width=OBS_WIDTH, height=OBS_HEIGHT, rgb=True):
    """Center-crop to match target aspect ratio (640x480 -> 576x480 for 120x100) then resize via INTER_AREA."""
    if frame.ndim == 3 and frame.shape[2] == 4:
        frame = frame[:, :, :3]

    h, w = frame.shape[:2]
    target_ratio = width / height
    if w / h > target_ratio:
        new_w = int(round(h * target_ratio))
        left = (w - new_w) // 2
        frame = frame[:, left:left + new_w]
    elif w / h < target_ratio:
        new_h = int(round(w / target_ratio))
        top = (h - new_h) // 2
        frame = frame[top:top + new_h, :]

    resized = cv2.resize(frame, (width, height), interpolation=cv2.INTER_AREA)
    if rgb:
        return cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
    return resized


# ======================================================================
# 4. Fixed-Rate Control Loop Timer
# ======================================================================
class LoopTimer:
    def __init__(self, period=CONTROL_PERIOD):
        self.period = float(period)
        self.next_tick = time.monotonic()
        self.overruns = 0

    def reset(self):
        self.next_tick = time.monotonic()

    def sleep(self):
        self.next_tick += self.period
        remaining = self.next_tick - time.monotonic()
        if remaining > 0:
            time.sleep(remaining)
        else:
            self.overruns += 1
            self.next_tick = time.monotonic()


# ======================================================================
# 5. CLI Calibration & Camera Probe
# ======================================================================
def probe_camera():
    """Let Picamera2 auto-exposure settle for 2s in your lab room and print values to lock."""
    cam = open_camera(lock_exposure=False)
    try:
        print("[Probe] Letting Auto-Exposure / AWB settle for 2.0 seconds...")
        time.sleep(2.0)
        meta = cam.capture_metadata()
        exp = meta.get("ExposureTime", EXPOSURE_TIME_US)
        gain = meta.get("AnalogueGain", ANALOGUE_GAIN)
        cg = meta.get("ColourGains", COLOUR_GAINS)
        print("\n=== Copy these locked values into src/car_config.py ===")
        print("LOCK_CAMERA_EXPOSURE = True")
        print(f"EXPOSURE_TIME_US = {int(exp)}")
        print(f"ANALOGUE_GAIN = {float(gain):.2f}")
        print(f"COLOUR_GAINS = ({float(cg[0]):.2f}, {float(cg[1]):.2f})")
        print("=======================================================")
    finally:
        cam.stop()


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python src/car_config.py probe-camera")
        print("  python src/car_config.py [straight|left|right] [seconds]")
        return

    cmd = sys.argv[1].lower()
    if cmd == "probe-camera":
        probe_camera()
        return

    steering_map = {"straight": 0.0, "forward": 0.0, "left": -1.0, "right": 1.0}
    if cmd not in steering_map:
        print(f"Unknown command: {cmd}")
        return

    duration = float(sys.argv[2]) if len(sys.argv) >= 3 else 3.0
    steering = steering_map[cmd]

    setup_gpio()
    try:
        print(f"[Calibrate] '{cmd}' (s={steering:+.1f}) for {duration:.1f}s starting in 3s...")
        time.sleep(3.0)
        left, right = drive_from_steering(steering)
        print(f"[Calibrate] Driving: L={left:.1f}%, R={right:.1f}%")
        time.sleep(duration)
    finally:
        cleanup_gpio()
        print("[Calibrate] Stopped.")


if __name__ == "__main__":
    main()
