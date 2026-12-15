# Autonomous Driving in Unity (BC / DAgger / RL)

โปรเจกต์ทดลองและเปรียบเทียบการขับรถอัตโนมัติในสภาพแวดล้อมจำลอง **Unity** ด้วย 3 แนวทางหลัก ได้แก่:

- **Behavior Cloning (BC)** — เรียนรู้เลียนแบบการขับจากชุดภาพที่มนุษย์เก็บด้วยโมเดล `NvidiaCNN` (PyTorch)
- **DAgger (Dataset Aggregation)** — ให้โมเดล BC ขับและให้มนุษย์กดแทรกแก้ไขพร้อมบันทึกภาพและสถิติลง Excel
- **Reinforcement Learning (PPO)** — เทรนเอเจนต์ด้วย PPO (`stable-baselines3`) แบบ Quantized Discrete 3 ค่า (`forward`, `left`, `right`) ตรงกับ BC/DAgger พร้อม Visual Domain Randomization และบันทึก TensorBoard, CSV, Excel

---

## โครงสร้างโปรเจกต์

```text
behavior_clonning/
├── src/
│   ├── collect_bc.py          # เก็บข้อมูลภาพสำหรับ Behavior Cloning (Unity พอร์ต 9092)
│   ├── train_bc.py            # เทรนโมเดล NvidiaCNN จาก datasets/forward_obstacle
│   ├── drive_dagger.py        # รัน DAgger (AI ขับ + มนุษย์กดแทรก) พร้อมบันทึกสถิติ Excel
│   ├── dagger_log.py          # ตัวช่วยบันทึกสถิติการทำ DAgger ลง Excel
│   ├── train_rl.py            # เทรน PPO ตั้งแต่เริ่มต้น (Unity พอร์ต 9091)
│   ├── resume_train_rl.py     # โหลดโมเดล PPO และ VecNormalize เดิมมาเทรนต่อ
│   ├── train_log.py           # ตัวช่วยบันทึกสถิติการเทรน RL ลง CSV และ Excel
│   ├── drive_rl.py            # ทดสอบขับด้วยโมเดล PPO (พอร์ต 9091)
│   ├── drive.py               # สคริปต์กลางสำหรับให้โมเดล BC / DAgger / RL ขับใน Unity (พอร์ต 9092)
│   ├── model.py               # สถาปัตยกรรม NvidiaCNN (3 คลาส: forward, left, right)
│   ├── unity_env.py           # Gymnasium Environment สำหรับ RL (Discrete 3 ค่า + Domain Randomization, พอร์ต 9091)
│   ├── unity_manual_env.py    # Environment สำหรับเก็บข้อมูล / DAgger / ทดสอบขับ (TCP พอร์ต 9092)
│   ├── train_datasets/
│   │   ├── dataset.py         # โหลดภาพ, ทำ Horizontal Flip และบาลานซ์คลาส
│   │   └── train.py           # สคริปต์เทรน BC จาก datasets/dataset_5
│   └── unity/
│       └── CarAgent.cs        # สคริปต์ฝั่ง Unity สำหรับเชื่อมต่อ TCP พอร์ต 9091
├── datasets/                  # โฟลเดอร์เก็บชุดข้อมูลภาพ (ไม่ถูก track ใน git)
├── models/                    # โฟลเดอร์เก็บโมเดลที่เทรนแล้ว (models/bc/, models/rl/)
├── logs/                      # โฟลเดอร์เก็บ log การเทรน, TensorBoard และ Excel
├── images/                    # ภาพประกอบสนามและภาพ debug (images/debug/ai_vision.jpg)
├── docs/                      # เอกสารประกอบโครงงาน
├── requirements.txt           # รายการไลบรารี Python ที่ต้องติดตั้ง
└── .gitignore
```

---

## การติดตั้ง

1. สร้างและเปิดใช้งาน Virtual Environment (แนะนำ Python 3.11):

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

2. ติดตั้งไลบรารีที่จำเป็น:

```powershell
pip install -r requirements.txt
```

> **หมายเหตุ (NVIDIA GPU):** หากต้องการใช้ CUDA ให้ติดตั้ง PyTorch ให้ตรงกับเวอร์ชัน CUDA ของเครื่อง เช่น
> ```powershell
> pip install torch --index-url https://download.pytorch.org/whl/cu124
> ```

---

## การเชื่อมต่อกับ Unity

ก่อนรันสคริปต์ฝั่ง Python ให้เปิดโปรเจกต์ใน **Unity Editor** และกด **Play** ก่อนทุกครั้ง โดยพอร์ต TCP ที่ใช้งานมี 2 ชุด:

| พอร์ต | ฝั่ง Unity | ฝั่ง Python | การใช้งาน |
|---:|---|---|---|
| `9091` | `CarAgent.cs` | `unity_env.py` | เทรนและรัน RL (`train_rl.py`, `resume_train_rl.py`, `drive_rl.py`) |
| `9092` | `CarAgentManual.cs` | `unity_manual_env.py` | เก็บข้อมูล BC, ทำ DAgger และทดสอบขับ (`collect_bc.py`, `drive_dagger.py`, `drive.py`) |

---

## วิธีใช้งาน

### 1. Behavior Cloning (BC)

**เก็บข้อมูลภาพ** (บันทึกลง `datasets/forward_obstacle/`):

```powershell
python src/collect_bc.py
```

- ปุ่มควบคุม: `↑` เดินหน้า | `←` เลี้ยวซ้าย | `→` เลี้ยวขวา | `R` รีเซ็ตรถ | `Q` ออก

**เทรนโมเดล NvidiaCNN** (เซฟแยกโฟลเดอร์ที่ `models/bc/<run_tag>/` พร้อม Excel log ที่ `logs/bc/<run_tag>/` และแบ่ง Train/Val ตาม episode ป้องกัน Data Leakage):

```powershell
# Baseline ไม่ใช้ DR
python src/train_bc.py --data-dirs datasets/forward_normal datasets/reverse_normal datasets/forward_obstacle --dr-level none --seed 42

# B1: เปิด Visual Domain Randomization (narrow | medium | wide)
python src/train_bc.py --data-dirs datasets/forward_obstacle --dr-level medium --seed 42

# B2: Fine-tune จากโมเดล Unity ด้วยข้อมูลรถจริงแบบคุมงบเฟรม (300 / 600 / 900)
python src/train_bc.py --data-dirs datasets/real_dagger --init-model models/bc/bc_nodr_s42/bc_nodr_s42_best.pth --max-samples 300 --seed 42
```

*(หรือใช้ `python src/train_datasets/train.py` สำหรับเทรนจากชุดข้อมูล `datasets/dataset_5/`)*

---

### 2. DAgger

ให้โมเดล BC ขับและกดปุ่มแทรกเมื่อรถขับพลาด พร้อมบันทึกภาพใหม่ลง `datasets/dagger_unity_3/` และสรุปผลเป็น Excel ลง `logs/dagger_unity/`:

```powershell
python src/drive_dagger.py
```

- ก่อนรัน ตรวจสอบ path ของ `MODEL_FILE` ใน `src/drive_dagger.py` ให้ตรงกับไฟล์ `.pth` ใน `models/bc/`
- ปุ่มควบคุม: `↑` / `←` / `→` กดแทรกเพื่อสอนโมเดล | `↓` เบรก | `R` รีเซ็ตรถ | `Q` ออก

---

### 3. Reinforcement Learning (PPO)

**เริ่มเทรนใหม่** (แยกโฟลเดอร์เซฟอัตโนมัติตามโหมด DR และ seed เพื่อไม่ให้เซฟทับกันที่ `models/rl/<run_tag>/` และ `logs/rl/<run_tag>/`):

```powershell
# Baseline ไม่ใช้ DR (สำหรับ E1 / M5)
python src/train_rl.py --dr-mode none --seed 42

# Ablation B1: สุ่มภาพอย่างเดียว / สุ่มพลวัตอย่างเดียว / สุ่มทั้งคู่ (ระดับ: narrow | medium | wide)
python src/train_rl.py --dr-mode visual --dr-level medium --seed 42
python src/train_rl.py --dr-mode dynamics --dr-level medium --seed 42
python src/train_rl.py --dr-mode both --dr-level medium --seed 42
```

**เทรนต่อจากโมเดลเดิม:**

```powershell
python src/resume_train_rl.py --model models/rl/ppo_none_s42/ppo_none_s42_final.zip --dr-mode none
```

**ดูกราฟการเทรนด้วย TensorBoard:**

```powershell
tensorboard --logdir logs/rl
```

**ทดสอบขับด้วยโมเดล RL (พอร์ต 9091, ปิด DR อัตโนมัติ):**

```powershell
python src/drive_rl.py --model models/rl/ppo_none_s42/ppo_none_s42_lap_complete.zip
```

---

### 4. ทดสอบขับและจับเวลาด้วย `drive.py` (รองรับทั้ง BC / DAgger / RL)

```powershell
# โมเดล BC หรือ DAgger (.pth)
python src/drive.py --type bc --model models/bc/nvidia_model_obstacle_5_2.pth
python src/drive.py --type dagger --model models/bc/model_unity_da_2.pth

# โมเดล RL (.zip)
python src/drive.py --type rl --model models/rl/ppo_car_lap_complete.zip
```

- ปุ่มควบคุม: `R` รีเซ็ตรถ | `Q` ออก

---

### 5. ชุดสคริปต์ประเมินผลและวิเคราะห์ Sim-to-Real (A1–A4 และสถิติ)

```powershell
# A1: ทดสอบอัตโนมัติใน Unity 30 รอบ/เงื่อนไข (รองรับทั้ง bc/dagger/rl + --append-excel)
python src/eval_unity.py --type rl --model models/rl/ppo_none_s42/ppo_none_s42_lap_complete.zip --model-id M5 --condition S1F --episodes 30 --append-excel

# A2: ประเมิน Open-loop MAE & 3-Class Accuracy บนชุดภาพจริงจาก log ผู้สอน
python src/eval_open_loop.py --type bc --model models/bc/bc_nodr_s42/bc_nodr_s42_best.pth --data-dir datasets/real_s1f

# A3: วิเคราะห์ช่องว่างด้านภาพ (Feature PCA + t-SNE + RBF-MMD + Grad-CAM)
python src/analyze_visual_gap.py --type bc --model models/bc/bc_nodr_s42/bc_nodr_s42_best.pth --sim-dir datasets/forward_normal --real-dir datasets/real_s1f

# A4: ทดสอบลำดับคำสั่ง steering แบบ Open-loop + วัด Latency ใน Unity (ชุดคำสั่งเดียวกับ raspi_updates/benchmark_a4_pi.py)
python src/eval_dynamics_unity.py --reps 5

# วิเคราะห์สถิติทั้งหมดจาก Excel แผนการทดลอง (Wilson 95% CI, Fisher+Holm, Mann-Whitney U, Bootstrap Gap CI)
python src/analyze_stats.py --excel docs/sim_to_real_experiment_plan.xlsx
```

> **ชุดไฟล์ฝั่ง Raspberry Pi:** อยู่ในโฟลเดอร์ `raspi_updates/` (`car_config.py`, `benchmark_a4_pi.py`, `eval_pi.py`, `README_RASPI_PATCH.md`) พร้อมก๊อปไปวางใน `behevior_cloning_raspi/src/` ได้ทันที
