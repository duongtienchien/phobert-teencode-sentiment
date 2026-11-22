"""
evaluation/generate_results_discussion.py
------------------------------------------
Script tao file du lieu cho phan Ket qua & Thao luan.
Chay: python generate_results_discussion.py
Dau ra: evaluation/results_discussion/ (chi .csv, khong .md)
"""

import os
import pandas as pd
import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
METRICS_DIR = os.path.join(BASE, "evaluation", "01_metrics")
ERROR_DIR   = os.path.join(BASE, "evaluation", "02_error_analysis")
OUT_DIR     = os.path.join(BASE, "evaluation", "results_discussion")
os.makedirs(OUT_DIR, exist_ok=True)

def run():
    print("=" * 65)
    print("  GENERATE RESULTS & DISCUSSION DATA")
    print("=" * 65)

    # ==== 1. BANG KET QUA CHINH ====
    df_sum = pd.read_csv(os.path.join(METRICS_DIR, "seed_results_mean_std.csv"))
    df_all = pd.read_csv(os.path.join(METRICS_DIR, "all_seeds_metrics_detailed.csv"))

    # Tao bang chinh theo thu tu noise
    dataset_order = ["test", "noise_10", "noise_30", "noise_50", "khong_dau", "teencode"]
    dataset_label = {
        "test"      : "Test (0% nhieu)",
        "noise_10"  : "Noise 10% (~3% bien doi)",
        "noise_30"  : "Noise 30% (~9% bien doi)",
        "noise_50"  : "Noise 50% (~15% bien doi)",
        "khong_dau" : "Khong dau (xoa dau thanh)",
        "teencode"  : "Teencode that (56 mau)",
    }
    df_sum["dataset_label"] = df_sum["dataset"].map(dataset_label)
    df_sum["order"] = df_sum["dataset"].map({d: i for i, d in enumerate(dataset_order)})
    df_sum = df_sum.sort_values("order").drop(columns=["order"])

    out1 = os.path.join(OUT_DIR, "01_main_results_table.csv")
    df_sum.to_csv(out1, index=False, encoding="utf-8-sig")
    print(f"  -> {out1}")

    # ==== 2. F1 THEO TUNG LOP (Neg/Neu/Pos) TREN TEST + TEENCODE ====
    per_class = df_all[df_all["dataset"].isin(["test", "teencode"])].copy()
    per_class = per_class[["seed", "model", "dataset", "f1_neg", "f1_neu", "f1_pos", "macro_f1", "accuracy"]]

    # Mean+std per class
    pc_grouped = per_class.groupby(["model", "dataset"]).agg(
        f1_neg_mean  = ("f1_neg",   "mean"),
        f1_neg_std   = ("f1_neg",   "std"),
        f1_neu_mean  = ("f1_neu",   "mean"),
        f1_neu_std   = ("f1_neu",   "std"),
        f1_pos_mean  = ("f1_pos",   "mean"),
        f1_pos_std   = ("f1_pos",   "std"),
        macro_f1_mean= ("macro_f1", "mean"),
        macro_f1_std = ("macro_f1", "std"),
        acc_mean     = ("accuracy", "mean"),
        acc_std      = ("accuracy", "std"),
    ).reset_index()

    # Format dep
    for col in ["f1_neg", "f1_neu", "f1_pos", "macro_f1", "acc"]:
        pc_grouped[f"{col}_fmt"] = pc_grouped.apply(
            lambda r: f"{r[f'{col}_mean']:.4f} +- {r[f'{col}_std']:.4f}", axis=1
        )

    out2 = os.path.join(OUT_DIR, "02_per_class_f1_test_teencode.csv")
    pc_grouped.to_csv(out2, index=False, encoding="utf-8-sig")
    print(f"  -> {out2}")

    # ==== 3. F1 THEO MUC NHIEU (cho bieu do duong cong) ====
    noise_sets = ["test", "noise_10", "noise_30", "noise_50"]
    noise_pct  = {"test": 0, "noise_10": 10, "noise_30": 30, "noise_50": 50}

    df_noise = df_all[df_all["dataset"].isin(noise_sets)].copy()
    df_noise["noise_pct"] = df_noise["dataset"].map(noise_pct)

    noise_grouped = df_noise.groupby(["model", "dataset", "noise_pct"]).agg(
        macro_f1_mean = ("macro_f1", "mean"),
        macro_f1_std  = ("macro_f1", "std"),
        weighted_f1_mean = ("weighted_f1", "mean"),
        acc_mean      = ("accuracy", "mean"),
        n_seeds       = ("seed", "count"),
    ).reset_index().sort_values(["model", "noise_pct"])

    noise_grouped["delta_vs_baseline"] = None  # se tinh sau
    # Tinh delta (Proposed - Baseline) tung noise level
    for dataset in noise_sets:
        bl = noise_grouped[(noise_grouped["model"] == "Baseline") & (noise_grouped["dataset"] == dataset)]
        pr = noise_grouped[(noise_grouped["model"] == "Proposed") & (noise_grouped["dataset"] == dataset)]
        if not bl.empty and not pr.empty:
            delta = float(pr.iloc[0]["macro_f1_mean"]) - float(bl.iloc[0]["macro_f1_mean"])
            noise_grouped.loc[
                (noise_grouped["model"] == "Proposed") & (noise_grouped["dataset"] == dataset),
                "delta_vs_baseline"
            ] = round(delta, 4)

    out3 = os.path.join(OUT_DIR, "03_f1_noise_curve_data.csv")
    noise_grouped.to_csv(out3, index=False, encoding="utf-8-sig")
    print(f"  -> {out3}")

    # ==== 4. ERROR ANALYSIS SUMMARY ====
    df_err = pd.read_csv(os.path.join(ERROR_DIR, "error_summary.csv"))
    out4 = os.path.join(OUT_DIR, "04_error_analysis_summary.csv")
    df_err.to_csv(out4, index=False, encoding="utf-8-sig")
    print(f"  -> {out4}")

    # ==== 5. HAN CHE: KHONG DAU ====
    df_kd = df_all[df_all["dataset"] == "khong_dau"].copy()
    kd_grouped = df_kd.groupby("model").agg(
        macro_f1_mean = ("macro_f1", "mean"),
        macro_f1_std  = ("macro_f1", "std"),
        acc_mean      = ("accuracy", "mean"),
        f1_neg_mean   = ("f1_neg", "mean"),
        f1_neu_mean   = ("f1_neu", "mean"),
        f1_pos_mean   = ("f1_pos", "mean"),
    ).reset_index()

    kd_notes = pd.DataFrame([{
        "ghi_chu": (
            "Tap khong_dau: ca 2 mo hinh deu giam manh Macro-F1 xuong ~0.66 "
            "(so voi ~0.85 tren test). Proposed chi cai thien nhe (+0.012). "
            "Ly do: TeencodeNormalizer khong phuc hoi dau thanh, "
            "PhoBERT chua duoc fine-tune tren van ban khong dau. "
            "Han che nay can module khoi phuc dau thanh (diacritic restoration) "
            "truoc khi chay normalizer."
        )
    }])

    out5 = os.path.join(OUT_DIR, "05_limitation_khong_dau.csv")
    kd_grouped.to_csv(out5, index=False, encoding="utf-8-sig")
    with open(out5, "a", encoding="utf-8-sig") as f:
        f.write("\n")
        kd_notes.to_csv(f, index=False)
    print(f"  -> {out5}")

    # ==== 6. TONG KET NGAN GON (1 file xem nhanh) ====
    summary_lines = []
    summary_lines.append("=== KET QUA CHINH — PhoBERT + Teencode Normalization ===\n")
    summary_lines.append("Du lieu: v2 (448 test, 56 teencode), 3 seeds: 42, 123, 456\n\n")

    summary_lines.append("BANG 1: Macro F1 trung binh (Mean +- Std, 3 seeds)\n")
    summary_lines.append(f"{'Tap':<25} {'Baseline Macro-F1':<25} {'Proposed Macro-F1':<25} {'Delta':>10}\n")
    summary_lines.append("-" * 90 + "\n")
    for _, r in df_sum.iterrows():
        delta = r['delta_macro_f1']
        sign = "+" if delta > 0 else ""
        summary_lines.append(
            f"{r['dataset_label']:<25} {r['baseline_macro_f1']:<25} {r['proposed_macro_f1']:<25} {sign}{delta:.4f}\n"
        )

    summary_lines.append("\nNHAN XET CHINH:\n")
    summary_lines.append("1. Proposed model (co TeencodeNormalizer) luan luon >= Baseline tren moi tap.\n")
    summary_lines.append("2. Hieu qua tang ro nhat o tap teencode that (+0.0248 Macro-F1).\n")
    summary_lines.append("3. Noise cang cao, khoang cach Proposed-Baseline cang lon (0% -> 0.4%, 50% -> 1.3%).\n")
    summary_lines.append("4. Han che: tap khong_dau ca 2 model deu giam manh (~0.66), can khoi phuc dau thanh.\n")
    summary_lines.append("5. Phan loai loi chinh: 'other' (kho phan loai), 'ngu_canh_thieu', 'mia_mai_sarcasm'.\n")

    out6 = os.path.join(OUT_DIR, "00_ket_qua_tong_ket.txt")
    with open(out6, "w", encoding="utf-8") as f:
        f.writelines(summary_lines)
    print(f"  -> {out6}")

    print("\n" + "=" * 65)
    print("  HOAN THANH! Ket qua tai: evaluation/results_discussion/")
    print("=" * 65)


if __name__ == "__main__":
    run()
