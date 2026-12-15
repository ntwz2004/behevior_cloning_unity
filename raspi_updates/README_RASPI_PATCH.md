# ชุดไฟล์อัปเดตสำหรับ Raspberry Pi (`behevior_cloning_raspi`)

ก๊อปไฟล์ทั้ง 3 ไฟล์ในโฟลเดอร์ `raspi_updates/` ไปวางในโฟลเดอร์ `src/` ของโปรเจกต์ `behevior_cloning_raspi` บน Raspberry Pi:

| ไฟล์ในโฟลเดอร์นี้ | ปลายทางบน Raspberry Pi | หน้าที่ |
|---|---|---|
| `car_config.py` | `src/car_config.py` (วางแทนไฟล์เดิม) | แก้ไม่ให้ล้อในถูก clip (`BASE_SPEED=30, MAX_DIFF=20, MIN=10`) + เพิ่มคำสั่ง `probe-camera` และล็อก Exposure/AWB ใน `Picamera2` |
| `benchmark_a4_pi.py` | `src/benchmark_a4_pi.py` (เพิ่มใหม่) | ทดสอบ **A4**: วัด End-to-End Latency (`capture → preprocess → infer → PWM`) 500 step + รันชุดคำสั่ง open-loop steering เดียวกับ Unity |
| `eval_pi.py` | `src/eval_pi.py` (เพิ่มใหม่) | รันทดสอบขับจริงรายรอบ (BC / DAgger / PPO) พร้อมบันทึก Outcome, Checkpoints/PCR, แบต, Latency, FPS ลง CSV ตรงคอลัมน์ของชีต `3_E1_Trial_Log` |

---

## ขั้นตอนการใช้งานบน Raspberry Pi

### 1. ล็อกค่าแสงกล้องให้คงที่ในห้องทดลอง (ทำครั้งเดียวก่อนเก็บข้อมูล)
```bash
python src/car_config.py probe-camera
```
นำค่า `EXPOSURE_TIME_US`, `ANALOGUE_GAIN`, `COLOUR_GAINS` ที่พิมพ์ออกมาไปใส่ใน `src/car_config.py` และเปลี่ยน `LOCK_CAMERA_EXPOSURE = True`

### 2. รันการทดลอง A4 (วัด Latency + พลวัต Open-loop)
```bash
# วัด End-to-End Latency 500 step (แบบ --dry-run ล้อไม่หมุน)
python src/benchmark_a4_pi.py --mode latency --type bc --model models/bc_model.pth --steps 500 --dry-run
python src/benchmark_a4_pi.py --mode latency --type rl --model models/ppo_none_s42_lap_complete.zip --steps 500 --dry-run

# รันลำดับคำสั่ง steering ชุดเดียวกับ eval_dynamics_unity.py (5 รอบ, ถ่ายวิดีโอมุมสูง)
python src/benchmark_a4_pi.py --mode dynamics --reps 5
```

### 3. รันทดสอบขับจริงและบันทึกผลลง CSV (A1 / E1 / E3 / E4)
```bash
python src/eval_pi.py --type rl --model models/ppo_none_s42_lap_complete.zip --model-id M5 --condition S1F --trials 10
python src/eval_pi.py --type bc --model models/bc_nodr_s42_best.pth --model-id M3 --condition S1F --trials 10
```

---

## จุดเล็กๆ บน repo `behevior_cloning_raspi` ที่ควรแก้เพิ่ม (หลังเปลี่ยนชื่อ `source/` → `src/`)
1. `src/collect_data.py`: เปลี่ยน `import source.car_config as car` เป็น `import car_config as car` และแก้โฟลเดอร์เซฟให้ตรงกับ `web_control.py` (`datasets/dataset_bc/<scenario>`)
2. `src/autodrive.py` (สคริปต์เก่า): เปลี่ยน `from source.model import NvidiaCNN` เป็น `from model import NvidiaCNN` และขนาดภาพจาก `240x200` เป็น `120x100` (หรือเลิกใช้แล้วใช้ `web_control.py` / `eval_pi.py` แทน)
3. `src/web_static/index.html` & `app.js`: เปลี่ยนค่าข้อความตั้งต้น `30.0` / `25` ให้ตรงกับ `car_config.py` (`BASE_SPEED = 30.0`, `MAX_DIFF = 20.0`)
