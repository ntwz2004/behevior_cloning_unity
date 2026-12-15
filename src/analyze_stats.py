"""
Section 5 Statistical Analysis Suite (Pure Python + NumPy + OpenPyXL — no scipy needed).
Reads trial data directly from docs/sim_to_real_experiment_plan.xlsx (sheet '3_E1_Trial_Log')
or from a CSV file, and computes:
  1. Success Rate (SR) + Wilson 95% CI
  2. Progress-before-Failure (PCR): Median, IQR, Mean, SD
  3. Failure Breakdown (Collision / Off-track / Timeout)
  4. Sim-to-Real Gap (SR_sim - SR_real) & Retention Ratio (SR_real / SR_sim) + Bootstrap 95% CI (10,000 resamples)
  5. Pre-registered Pairwise Comparisons:
       - Two-sided Fisher's Exact Test (exact hypergeometric) + Holm-Bonferroni p-value adjustment
       - Two-sided Mann-Whitney U Test (with tie correction) for PCR

Example:
  python src/analyze_stats.py --excel docs/sim_to_real_experiment_plan.xlsx
  python src/analyze_stats.py --csv logs/eval_unity/eval_a1_M5_S1F.csv
"""

import argparse
from collections import defaultdict
import csv
from datetime import datetime
import math
import os
import sys

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font

SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SRC_DIR, ".."))


# ----------------------------------------------------------------------
# Exact Statistical Functions (Pure Python / NumPy)
# ----------------------------------------------------------------------
def wilson_ci(k, n, z=1.959964):
    if n <= 0:
        return float("nan"), float("nan")
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = p + z2 / (2.0 * n)
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)
    return max(0.0, (center - margin) / denom), min(1.0, (center + margin) / denom)


def _hypergeom_pmf(a, r1, r2, c1):
    n = r1 + r2
    b = c1 - a
    if a < 0 or b < 0 or a > r1 or b > r2:
        return 0.0
    log_p = (
        math.lgamma(r1 + 1) - math.lgamma(a + 1) - math.lgamma(r1 - a + 1)
        + math.lgamma(r2 + 1) - math.lgamma(b + 1) - math.lgamma(r2 - b + 1)
        - (math.lgamma(n + 1) - math.lgamma(c1 + 1) - math.lgamma(n - c1 + 1))
    )
    return math.exp(log_p)


def fisher_exact_two_sided(k1, n1, k2, n2):
    """Exact two-sided Fisher's test for 2x2 table [[k1, n1-k1], [k2, n2-k2]]."""
    if n1 <= 0 or n2 <= 0:
        return float("nan")
    r1, r2 = n1, n2
    c1 = k1 + k2
    p_obs = _hypergeom_pmf(k1, r1, r2, c1)
    a_min = max(0, c1 - r2)
    a_max = min(r1, c1)
    p_val = 0.0
    for a in range(a_min, a_max + 1):
        p = _hypergeom_pmf(a, r1, r2, c1)
        if p <= p_obs + 1e-12:
            p_val += p
    return min(1.0, p_val)


def holm_bonferroni(p_values):
    """Holm step-down adjustment for multiple pairwise comparisons."""
    m = len(p_values)
    indexed = [(i, p) for i, p in enumerate(p_values) if not math.isnan(p)]
    if not indexed:
        return [float("nan")] * m
    indexed.sort(key=lambda x: x[1])
    k_valid = len(indexed)
    adjusted = [float("nan")] * m
    running_max = 0.0
    for rank, (orig_i, p) in enumerate(indexed):
        adj = min(1.0, p * (k_valid - rank))
        running_max = max(running_max, adj)
        adjusted[orig_i] = running_max
    return adjusted


def mann_whitney_u_two_sided(x, y):
    """Two-sided Mann-Whitney U test with average tie ranks and continuity-corrected normal p-value."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n1, n2 = len(x), len(y)
    if n1 == 0 or n2 == 0:
        return float("nan"), float("nan")

    combined = np.concatenate([x, y])
    order = np.argsort(combined, kind="mergesort")
    sorted_vals = combined[order]
    n = n1 + n2

    ranks = np.empty(n, dtype=np.float64)
    tie_term = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and sorted_vals[j + 1] == sorted_vals[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i: j + 1]] = avg_rank
        t = j - i + 1
        if t > 1:
            tie_term += (t ** 3 - t)
        i = j + 1

    r1 = float(np.sum(ranks[:n1]))
    u1 = r1 - n1 * (n1 + 1) / 2.0
    u2 = n1 * n2 - u1
    u = min(u1, u2)

    mu = n1 * n2 / 2.0
    denom_tie = n * (n - 1)
    var = (n1 * n2 / 12.0) * ((n + 1.0) - (tie_term / denom_tie if denom_tie > 0 else 0.0))
    if var <= 1e-12:
        return float(u), 1.0

    z = (abs(u - mu) - 0.5) / math.sqrt(var)
    z = max(0.0, z)
    p_val = math.erfc(z / math.sqrt(2.0))
    return float(u), min(1.0, float(p_val))


def bootstrap_gap_ci(sim_outcomes, real_outcomes, n_boot=10000, seed=42):
    """Bootstrap 95% CI for Delta_SR = SR_sim - SR_real and Ratio = SR_real / SR_sim."""
    sim_arr = np.asarray(sim_outcomes, dtype=np.float64)
    real_arr = np.asarray(real_outcomes, dtype=np.float64)
    if len(sim_arr) == 0 or len(real_arr) == 0:
        return (float("nan"), float("nan"), float("nan")), (float("nan"), float("nan"), float("nan"))

    rng = np.random.default_rng(seed)
    sim_boot = rng.choice(sim_arr, size=(n_boot, len(sim_arr)), replace=True).mean(axis=1)
    real_boot = rng.choice(real_arr, size=(n_boot, len(real_arr)), replace=True).mean(axis=1)

    gap_pt = float(sim_arr.mean() - real_arr.mean())
    gap_dist = sim_boot - real_boot
    gap_lo, gap_hi = float(np.percentile(gap_dist, 2.5)), float(np.percentile(gap_dist, 97.5))

    if sim_arr.mean() > 0:
        ratio_pt = float(real_arr.mean() / sim_arr.mean())
        valid = sim_boot > 0
        ratio_dist = real_boot[valid] / sim_boot[valid]
        r_lo, r_hi = float(np.percentile(ratio_dist, 2.5)), float(np.percentile(ratio_dist, 97.5))
    else:
        ratio_pt, r_lo, r_hi = float("nan"), float("nan"), float("nan")

    return (gap_pt, gap_lo, gap_hi), (ratio_pt, r_lo, r_hi)


# ----------------------------------------------------------------------
# Data Loaders (Excel '3_E1_Trial_Log' or CSV)
# ----------------------------------------------------------------------
def _parse_pcr(val, outcome, cp, total_cp):
    if outcome == "Success":
        return 1.0
    if isinstance(val, (int, float)):
        return float(val) / 100.0 if val > 1.0 else float(val)
    if isinstance(val, str):
        s = val.strip().replace("%", "")
        if s and not s.startswith("="):
            try:
                v = float(s)
                return v / 100.0 if v > 1.0 else v
            except ValueError:
                pass
    if cp is not None and total_cp:
        try:
            return min(1.0, float(cp) / float(total_cp))
        except (ValueError, ZeroDivisionError):
            pass
    return 0.0


def load_trials_from_excel(excel_path, sheet_name="3_E1_Trial_Log"):
    wb = load_workbook(excel_path, data_only=True)
    ws = wb[sheet_name]
    trials = []
    for r in range(5, ws.max_row + 1):
        env = ws.cell(r, 3).value
        model_id = ws.cell(r, 4).value
        cond = ws.cell(r, 5).value
        outcome = ws.cell(r, 9).value
        if not env or not model_id or not outcome:
            continue
        cp = ws.cell(r, 10).value
        total_cp = ws.cell(r, 11).value or 10
        pcr = _parse_pcr(ws.cell(r, 12).value, str(outcome).strip(), cp, total_cp)
        trials.append({
            "env": str(env).strip(),
            "model_id": str(model_id).strip(),
            "condition": str(cond or "ALL").strip(),
            "outcome": str(outcome).strip(),
            "success": 1 if str(outcome).strip() == "Success" else 0,
            "pcr": pcr,
        })
    return trials


def load_trials_from_csv(csv_path):
    trials = []
    with open(csv_path, "r", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for row in reader:
            outcome = (row.get("Outcome") or "").strip()
            env = (row.get("Test_Env") or "").strip()
            model_id = (row.get("Model_ID") or "").strip()
            if not env or not model_id or not outcome:
                continue
            pcr = _parse_pcr(
                row.get("PCR (%)"),
                outcome,
                row.get("Checkpoints Passed") or row.get("Checkpoints\nPassed"),
                row.get("Total Checkpoints") or row.get("Total\nCheckpoints") or 10,
            )
            trials.append({
                "env": env,
                "model_id": model_id,
                "condition": (row.get("Condition") or "ALL").strip(),
                "outcome": outcome,
                "success": 1 if outcome == "Success" else 0,
                "pcr": pcr,
            })
    return trials


def summarize_group(items):
    n = len(items)
    k = sum(x["success"] for x in items)
    sr = k / n if n else float("nan")
    w_lo, w_hi = wilson_ci(k, n)
    pcrs = np.array([x["pcr"] for x in items], dtype=np.float64) if n else np.array([])
    return {
        "n": n,
        "pass": k,
        "sr": sr,
        "w_lo": w_lo,
        "w_hi": w_hi,
        "pcr_mean": float(np.mean(pcrs)) if n else float("nan"),
        "pcr_med": float(np.median(pcrs)) if n else float("nan"),
        "pcr_iqr": float(np.percentile(pcrs, 75) - np.percentile(pcrs, 25)) if n else float("nan"),
        "col": sum(1 for x in items if x["outcome"] == "Collision"),
        "off": sum(1 for x in items if x["outcome"] == "Off-track"),
        "to": sum(1 for x in items if x["outcome"] == "Timeout"),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Section 5 Statistical Analysis (Wilson CI, Fisher+Holm, Mann-Whitney U, Bootstrap Gap).")
    parser.add_argument("--excel", default=os.path.join("docs", "sim_to_real_experiment_plan.xlsx"), help="Path ของไฟล์ Excel")
    parser.add_argument("--csv", nargs="*", default=None, help="ใช้ไฟล์ CSV 1 ไฟล์ขึ้นไปแทน Excel")
    parser.add_argument("--n-boot", type=int, default=10000, help="Bootstrap resamples (default: 10000)")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main():
    args = parse_args()
    resolve = lambda p: p if os.path.isabs(p) or os.path.exists(p) else os.path.join(PROJECT_DIR, p)

    trials = []
    if args.csv:
        for p in args.csv:
            trials.extend(load_trials_from_csv(resolve(p)))
    else:
        trials = load_trials_from_excel(resolve(args.excel))

    if not trials:
        print("[Stats] No completed trial records found yet (Outcome column is still empty).")
        print("        Fill in trials in '3_E1_Trial_Log' (or pass --csv) and run again.")
        return

    by_model_env = defaultdict(list)
    by_model_cond_env = defaultdict(list)
    for t in trials:
        by_model_env[(t["model_id"], t["env"])].append(t)
        by_model_cond_env[(t["model_id"], t["condition"], t["env"])].append(t)

    models = sorted({t["model_id"] for t in trials})

    # 1. Per-Model Summary + Sim-to-Real Gap Bootstrap CI
    print("\n================ 1. MODEL SUMMARY & SIM-TO-REAL GAP ================")
    summary_rows = []
    for m in models:
        sim_items = by_model_env.get((m, "Unity"), [])
        real_items = by_model_env.get((m, "Real"), [])
        s_stat = summarize_group(sim_items)
        r_stat = summarize_group(real_items)
        (gap, g_lo, g_hi), (ratio, rt_lo, rt_hi) = bootstrap_gap_ci(
            [x["success"] for x in sim_items],
            [x["success"] for x in real_items],
            n_boot=args.n_boot,
            seed=args.seed,
        )
        summary_rows.append((m, s_stat, r_stat, gap, g_lo, g_hi, ratio, rt_lo, rt_hi))
        sr_sim_s = f"{s_stat['sr']*100:5.1f}%" if s_stat["n"] else "  -  "
        sr_real_s = f"{r_stat['sr']*100:5.1f}% [{r_stat['w_lo']*100:.1f},{r_stat['w_hi']*100:.1f}]" if r_stat["n"] else "  -  "
        gap_s = f"{gap*100:+5.1f}% [{g_lo*100:+.1f},{g_hi*100:+.1f}]" if not math.isnan(gap) else "  -  "
        print(f"  {m:<6} | Sim(N={s_stat['n']:3d}): {sr_sim_s} | Real(N={r_stat['n']:2d}): {sr_real_s:<20} | Gap: {gap_s}")

    # 2. Pre-registered Pairwise Comparisons (Fisher + Holm, Mann-Whitney U)
    pre_pairs = [
        ("Real: M1 vs M2", ("M1", "Real"), ("M2", "Real")),
        ("Real: M3 vs M4", ("M3", "Real"), ("M4", "Real")),
        ("Real: M4 vs M5", ("M4", "Real"), ("M5", "Real")),
        ("Real: M1 vs M3", ("M1", "Real"), ("M3", "Real")),
        ("Real: M2 vs M4", ("M2", "Real"), ("M4", "Real")),
        ("Real->Sim: M1 Real vs M1 Unity", ("M1", "Real"), ("M1", "Unity")),
        ("Real->Sim: M2 Real vs M2 Unity", ("M2", "Real"), ("M2", "Unity")),
    ]
    pair_results = []
    raw_fisher_ps = []
    for label, g1, g2 in pre_pairs:
        a = by_model_env.get(g1, [])
        b = by_model_env.get(g2, [])
        if not a or not b:
            continue
        k1, n1 = sum(x["success"] for x in a), len(a)
        k2, n2 = sum(x["success"] for x in b), len(b)
        p_fish = fisher_exact_two_sided(k1, n1, k2, n2)
        u_stat, p_mwu = mann_whitney_u_two_sided([x["pcr"] for x in a], [x["pcr"] for x in b])
        raw_fisher_ps.append(p_fish)
        pair_results.append([label, f"{k1}/{n1} ({k1/n1*100:.1f}%)", f"{k2}/{n2} ({k2/n2*100:.1f}%)", p_fish, None, u_stat, p_mwu])

    adj_ps = holm_bonferroni(raw_fisher_ps)
    print("\n================ 2. PAIRWISE STATISTICAL TESTS ================")
    for row, p_adj in zip(pair_results, adj_ps):
        row[4] = p_adj
        print(f"  {row[0]:<32} | {row[1]} vs {row[2]} | Fisher p={row[3]:.4f} (Holm={p_adj:.4f}) | MWU U={row[5]:.1f} p={row[6]:.4f}")

    # 3. Export Excel Report
    out_dir = os.path.join(PROJECT_DIR, "logs", "stats")
    os.makedirs(out_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    xlsx_path = os.path.join(out_dir, f"sim_to_real_stats_{stamp}.xlsx")

    wb = Workbook()
    ws1 = wb.active
    ws1.title = "Model_Summary_Gap"
    ws1.append([
        "Model_ID", "N_Sim", "Pass_Sim", "SR_Sim", "PCR_Sim_Med",
        "N_Real", "Pass_Real", "SR_Real", "Wilson_Low", "Wilson_High",
        "PCR_Real_Med", "PCR_Real_IQR", "Col", "OffTrack", "Timeout",
        "Gap_Delta_SR", "Gap_CI_Low", "Gap_CI_High", "Retention_Ratio", "Ratio_CI_Low", "Ratio_CI_High",
    ])
    for m, s, r_st, gap, g_lo, g_hi, ratio, rt_lo, rt_hi in summary_rows:
        fmt = lambda v: "" if (v is None or math.isnan(v)) else round(v, 4)
        ws1.append([
            m, s["n"], s["pass"], fmt(s["sr"]), fmt(s["pcr_med"]),
            r_st["n"], r_st["pass"], fmt(r_st["sr"]), fmt(r_st["w_lo"]), fmt(r_st["w_hi"]),
            fmt(r_st["pcr_med"]), fmt(r_st["pcr_iqr"]), r_st["col"], r_st["off"], r_st["to"],
            fmt(gap), fmt(g_lo), fmt(g_hi), fmt(ratio), fmt(rt_lo), fmt(rt_hi),
        ])
    for c in ws1[1]:
        c.font = Font(bold=True)

    ws2 = wb.create_sheet("Pairwise_Tests")
    ws2.append(["Comparison", "Group_1_SR", "Group_2_SR", "Fisher_p", "Holm_adj_p", "MWU_U (PCR)", "MWU_p (PCR)"])
    for row in pair_results:
        ws2.append([row[0], row[1], row[2], round(row[3], 5), round(row[4], 5), round(row[5], 2), round(row[6], 5)])
    for c in ws2[1]:
        c.font = Font(bold=True)

    wb.save(xlsx_path)
    print(f"\n[Excel] Saved full statistical report: {xlsx_path}")


if __name__ == "__main__":
    main()
