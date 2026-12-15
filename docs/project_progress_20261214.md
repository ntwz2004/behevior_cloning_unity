# รายงานความคืบหน้าโครงงาน Sim-to-Real Autonomous Car (CPE2605)

**วันที่อัปเดต:** 14 ธันวาคม 2026  
**โปรเจกต์:** `c:\behavior_clonning` (Python / PyTorch / SB3) & `c:\Users\8659t\RL_Car` (Unity 6 Digital Twin)  
**Git Commit อ้างอิง:** `2ff2fbc` (มีไฟล์ที่แก้ไขและอัปเดตล่าสุดรอ commit)  
**เอกสารแผนการทดลองหลัก:** `docs/sim_to_real_experiment_plan.xlsx`

---

## 1. ภาพรวมความคืบหน้าแต่ละระยะ (Master Progress Summary)

| ระยะ (Phase) | ขอบเขตงาน | ฝั่ง PC / Unity | ฝั่ง Raspberry Pi (สนามจริง) | สถานะรวม |
|---|---|---|---|---|
| **Phase 0** | ตรึงสเปก, แก้บั๊กโค้ด, ตั้งค่า 10 Hz / Discrete(3) / 1-frame, เตรียมสคริปต์ | เสร็จครบ (รอ `git commit` & ปิดเช็กลิสต์) | เตรียมแพตช์ใน `raspi_updates/` แล้ว รอลงเครื่อง & Calibrate | **~80%** |
| **Phase 1 (E1 / A1)** | เมทริกซ์ 5 โมเดล × 4 เงื่อนไข (`S1F, S1R, S2F, S2R`) | **เสร็จครบ 100%** (M3 + M4 + M5 = **360 รอบ**) | รอเก็บ M1, M2 และวัด M1–M5 (200 รอบ) | **50%** |
| **Phase 2 (E2)** | A2 (Open-loop MAE) + A4 (Latency/Dynamics) + A3 (Feature Gap) | **A4 Unity เสร็จแล้ว** (`275 steps`, 5 reps) | รอเก็บภาพจริง (A2/A3) และรัน `benchmark_a4_pi.py` | **30%** |
| **Phase 3 (E3 / B1)** | Domain Randomization Ablation (`B1-V`, `B1-D`, `B1-VD`, `B1-BC`) | โค้ด DR พร้อมแล้ว — **พร้อมเริ่มเทรนใน Unity** | รอนำโมเดล DR ลงทดสอบสนามจริง (120 รอบ) | **15%** |
| **Phase 4 (E4 / B2)** | Sim-to-Real Fine-tuning ด้วย HG-DAgger บนรถจริง (3 รอบ) | โครงสร้างพร้อม | รอทำภาคสนามหลังจบ E1/E3 (80 รอบ) | **0%** |
| **เอกสาร CPE03** | ปรับแก้ 6 รายการในชีต `8_CPE03_Updates` ให้ตรงโค้ดจริง | สรุปตัวเลขฝั่ง Unity และ PDF รายงานครบแล้ว | รอผลสนามจริงเติมบทที่ 4–5 | **20%** |

---

## 2. สิ่งที่ดำเนินการเสร็จสิ้นแล้ว (Completed Milestones)

### 2.1 ระบบจำลองและสเปกควบคุมที่ตรึงตรงกัน (Locked Protocol)
- **Observation**: ภาพกล้อง `120 × 100` RGB/BGR JPEG (quality 85), `frame_stack = 1`
- **Action Space**: `Discrete(3)` (`0 = ตรง 0.0`, `1 = ซ้าย -1.0`, `2 = ขวา +1.0`), `THROTTLE = 0.4`
- **Control Frequency**: `10 Hz` (`fixedStepsPerAction = 5 × 0.02s = 0.10s`), TCP Port `9091` (`CarAgent.cs`) / `9092` (`CarAgentManual.cs`)
- **Unity `CarAgent.cs` (ซิงค์ตรงกันทั้ง 2 โปรเจกต์แล้ว)**:
  - รองรับ 10 Checkpoints (`cp1`–`cp10`) พร้อม `reverseRoute` และ `keepLastAsFinish`
  - รองรับ Dynamics DR (`maxSteeringMagnitude = 1.5`) และ Raycast 2 เส้น (`Layer 8: Line`, `trackBoundaryMask = 256`)
  - **เพิ่มระบบสุ่ม 4 เงื่อนไข (`randomizeConditionOnReset`)** แบบ **Balanced Shuffled Bag (Fisher-Yates)** สลับครบ `S1F / S1R / S2F / S2R` ทุก ๆ 4 episode พร้อมเปิด/ปิด `obstacleGroup` และหมุนรถ `180°` อัตโนมัติ ทำให้เทรน PPO 1 โมเดลวิ่งได้ครบ 4 เงื่อนไขโดยไม่เกิด Catastrophic Forgetting
  - ล็อก `randomizeStart` (`±0.04m`, `±0.03m`, `±3°`, `randomSeed = 42`) ให้ M3, M4, M5 เจอชุดจุดสตาร์ต N=30 เหมือนกันเป๊ะ

### 2.2 ผลการทดสอบ Phase 1 (E1) ฝั่ง Unity — ครบ 360 รอบ (`3_E1_Trial_Log` แถว 205–564)

| โมเดล | S1F | S1R | S2F | S2R | **รวม (N=120)** | **Wilson 95% CI** | **Mean PCR** | Col / Off / TO | Lap Time (s) | Mean CTE |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| **M3** (BC Unity) | 100.0% | 96.7% | 10.0% | 20.0% | **56.7%** (68/120) | [47.7%, 65.2%] | 70.9% | 33 / 19 / 0 | 46.06 ± 1.11 | 0.691 |
| **M4** (BC + HG-DAgger) | 100.0% | 93.3% | 66.7% | 16.7% | **69.2%** (83/120) | [60.4%, 76.7%] | 79.9% | 7 / 30 / 0 | 46.01 ± 0.77 | 0.753 |
| **M5** (RL PPO, No-DR) | **100.0%** | 76.7% | **83.3%** | **60.0%** | **80.0%** (96/120) | [72.0%, 86.2%] | **86.7%** | **7 / 17 / 0** | **45.34 ± 0.51** | **0.633** |

**ข้อค้นพบหลักเชิงสถิติ (Fisher's Exact + Holm-Bonferroni & Mann-Whitney U):**
- **M5 vs M3 (รวม 120 รอบ)**: M5 ชนะอย่างมีนัยสำคัญ (`80.0% vs 56.7%`, `+23.3%`, Holm `p = 0.0010`, MWU PCR `p = 0.0005`)
- **สนามมีสิ่งกีดขวาง S2 (`S2F + S2R`, N=60)**:
  - **M3 → M4 (DAgger)**: เพิ่มจาก `15.0% → 41.7%` (`+26.7%`, Holm `p = 0.0084`) ลดการชนจาก `33 → 7` แต่เกิด trade-off ออกนอกเลนเพิ่ม (`19 → 30`)
  - **M4 → M5 (PPO)**: พุ่งจาก `41.7% → 71.7%` (`+30.0%`, Holm `p = 0.0081`) แก้ปัญหา Off-track ของ DAgger ได้ชัดเจน (`30 → 17`) และวิ่งเกาะกลางเลนนิ่งที่สุด (`CTE = 0.633`)
- **จุดอ่อนเล็กน้อยของ M5**: บน `S1R` ได้ `76.7%` (Off-track 7) ต่ำกว่า M3 (`96.7%`) และ M4 (`93.3%`) เนื่องจาก PPO หยุดทันทีที่ผ่าน 8 รอบติด (332,395 steps)

### 2.3 ต้นทุนการเรียนรู้ (บันทึกแล้วในชีต `7_Learning_Cost` แถว 7–9)

| Model ID | ไฟล์โมเดล | เฟรมสาธิต (Unity) | รอบ DAgger / Presses | เวลาผู้สอน (นาที) | Unity Steps (RL) | เวลาฝึก (นาที) |
|---|---|---:|---:|---:|---:|---:|
| **M3** | `models/bc/M3_bc_unity/M3_bc_unity_best.pth` | 7,845 | 0 / 0 | 20.9 | 0 | 1.89 |
| **M4** | `models/bc/M4_dagger_unity/M4_dagger_unity_best.pth` | 7,978 | 3 / 84 | 43.9 | 0 | 9.79 |
| **M5** | `models/rl/ppo_none_s42/ppo_none_s42_lap_complete.zip` | 0 | 0 / 0 | 0 | 332,395 | 101.1 |

### 2.4 ผลทดสอบ A4 ฝั่ง Unity (บันทึกแล้วในชีต `4_E2_Gap_Diag_A2_A4_A3` แถว 25 และ 36–41)
- **Latency & Effective FPS** (`a4_unity_open_loop_20261214_202900.csv`, 5 reps × 55 steps = 275 steps, `Time Scale = 1`):
  - **Median**: `94.0 ms` | **P95**: `125.0 ms` | **Max**: `609.0 ms` | **Effective FPS**: `9.5 Hz` | **Overrun >100ms**: `43.6%` (`>110ms`: `6.2%`)
- **Open-loop Kinematics (Unity Digital Twin)**:
  - ความเร็วเชิงเส้น $v = 0.80\text{ m/s}$ | อัตราเลี้ยว $\omega_L = \omega_R = 80.0\text{ deg/s}$ | รัศมีเลี้ยว $R_L = R_R = 57.3\text{ cm}$ | ระยะเบี่ยงปลายทาง `0.0 cm` (Deterministic kinematic, zero slip)

---

## 3. งานที่ต้องทำต่อตามลำดับความสำคัญ (Next Actions)

### ลำดับที่ 1 — ทำต่อบน PC / Unity ได้ทันที (Phase 3: E3 / B1 Domain Randomization Ablation)
1. **Commit โค้ดฝั่ง PC** ให้ `git status` สะอาดและปิดรายการ Phase 0 (`P0-12`)
2. เทรนและวัดผลโมเดล DR 4 ตัวหลักใน Unity (ใช้ `randomizeConditionOnReset = true`, `Time Scale = 10`, ~1.5–2 ชม./โมเดล):
   - **`B1-V`**: `train_rl.py --dr-mode visual --dr-level medium --seed 42 --laps 8`
   - **`B1-D`**: `train_rl.py --dr-mode dynamics --dr-level medium --seed 42 --laps 8`
   - **`B1-VD`**: `train_rl.py --dr-mode both --dr-level medium --seed 42 --laps 8`
   - **`B1-BC`**: เทรน `NvidiaCNN` จากชุด `7,845` ภาพพร้อม Visual DR augmentation (`dataset.py`)
3. วัดผลใน Unity ด้วย `eval_unity.py` ครบ 4 เงื่อนไข (120 รอบ/โมเดล) ลงชีต `5_E3_DR_Ablation_B1` และ `7_Learning_Cost`

### ลำดับที่ 2 — งานภาคสนามบนรถจริง Raspberry Pi 4 (Phase 0 Pi + E1/E2/E3/E4 Real)
1. นำแพตช์ใน `raspi_updates/` (`car_config.py`, `eval_pi.py`, `benchmark_a4_pi.py`) ลง Raspberry Pi + ล็อก Exposure/Gain กล้อง + Calibrate PWM มอเตอร์
2. รัน **A4 บนรถจริง** (`benchmark_a4_pi.py --mode latency` และ `--mode dynamics`) กรอกลง `4_E2_Gap_Diag_A2_A4_A3` เพื่อดู `% Diff` ระหว่าง Unity กับรถจริง
3. เก็บข้อมูลและเทรน **M1 (BC Real)**, **M2 (BC + HG-DAgger Real)** และทดสอบ **M1–M5** บนสนามจริง (40 รอบ/โมเดล = 200 รอบ) → วัด **Sim-to-Real Gap (RQ1)**
4. รัน **A2 (`eval_open_loop.py`)** และ **A3 (Feature MMD / Grad-CAM)** แยกสาเหตุ Visual vs Dynamics Gap
5. ทดสอบโมเดล **B1 DR** บนสนามจริง (120 รอบ → ตอบ **RQ2**) และทำ **Phase 4 / B2** HG-DAgger Fine-tuning บนรถจริง 3 รอบ (80 รอบ → ตอบ **RQ3**)

### ลำดับที่ 3 — ปรับเอกสารเล่ม CPE03
- ไล่ปิดทั้ง 6 รายการในชีต `8_CPE03_Updates` (อัปเดตสถาปัตยกรรม 3-class, 1-frame, TCP Socket 9091/9092, และเพิ่มบทที่ 3.4–3.7)

---

## 4. ดัชนีไฟล์สำคัญปัจจุบัน (Key Artifacts)
- **รายงานผล E1 (PDF 3 หน้า)**: `docs/E1_Unity_M3_M4_M5_Report.pdf`
- **แผนและตารางบันทึกผลหลัก (Excel)**: `docs/sim_to_real_experiment_plan.xlsx`
- **โมเดลหลักฝั่ง Unity**:
  - `models/bc/M3_bc_unity/M3_bc_unity_best.pth`
  - `models/bc/M4_dagger_unity/M4_dagger_unity_best.pth`
  - `models/rl/ppo_none_s42/ppo_none_s42_lap_complete.zip`
- **Log การทดสอบ A4 Unity**: `logs/eval_a4/a4_unity_open_loop_20261214_202900.csv`
- **Unity Script (ซิงค์ตรงกัน 2 ฝั่ง)**: `C:\Users\8659t\RL_Car\Assets\CarAgent.cs` ↔ `c:\behavior_clonning\src\unity\CarAgent.cs`
- **แพตช์ฝั่ง Raspberry Pi**: `raspi_updates/README_RASPI_PATCH.md`, `car_config.py`, `eval_pi.py`, `benchmark_a4_pi.py`
