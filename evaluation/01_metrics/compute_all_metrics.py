"""
evaluation/01_metrics/compute_all_metrics.py  (v2 rewrite)
-----------------------------------------------------------
Nhanh feat/evaluation (Ni 3 - Son)  —  CN 22/11

Nhiem vu:
  - Chi dung du lieu v2 (448 mau test, 56 mau teencode)
  - Ghep du doan voi du lieu goc theo cot 'id'
  - Tinh Macro F1, Weighted F1, Precision, Recall, Confusion Matrix
    tren 6 tap test, bao cao Mean +- Std qua 3 seeds (42, 123, 456)
  - Ve bieu do day du
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    f1_score, accuracy_score, precision_score, recall_score,
    confusion_matrix,
)

matplotlib.rcParams["font.family"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE  = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # project root
PRED  = os.path.join(BASE, "model_outputs")
OUT   = os.path.dirname(os.path.abspath(__file__))                      # evaluation/01_metrics/
os.makedirs(OUT, exist_ok=True)

SEEDS   = [42, 123, 456]
MODELS  = ["Baseline", "Proposed"]
# Ten dataset khop voi ten file cua Ni 2
DATASETS = ["test", "noise_10", "noise_30", "noise_50", "khong_dau", "teencode"]

DATASET_DISPLAY = {
    "test"      : "test.csv (0% nhiễu)",
    "noise_10"  : "test_noise_10 (~3% biến đổi)",
    "noise_30"  : "test_noise_30 (~9% biến đổi)",
    "noise_50"  : "test_noise_50 (~15% biến đổi)",
    "khong_dau" : "test_khong_dau (bỏ dấu)",
    "teencode"  : "test_teencode (teencode thật)",
}
DATASET_SHORT = {
    "test"      : "Test gốc\n(0%)",
    "noise_10"  : "Nhiễu 10%\n(noise_10)",
    "noise_30"  : "Nhiễu 30%\n(noise_30)",
    "noise_50"  : "Nhiễu 50%\n(noise_50)",
    "khong_dau" : "Không dấu",
    "teencode"  : "Teencode\nthật",
}
LABEL_SHORT = ["Tiêu cực", "Trung tính", "Tích cực"]

# ---------------------------------------------------------------------------
# 1. DOC VA GHEP DU LIEU THEO ID
# ---------------------------------------------------------------------------
def load_preds_by_id(model: str, seed: int, dataset: str):
    """
    Doc file du doan cua Ni 2 (da co id).
    Tra ve (y_true, y_pred, df_pred).
    """
    prefix   = f"{model.lower()}_model_seed{seed}"  # e.g. baseline_model_seed42
    filename = f"{prefix}_{dataset}_predictions.csv"
    filepath = os.path.join(PRED, filename)

    if not os.path.exists(filepath):
        return None, None, None

    df = pd.read_csv(filepath)
    # File da co id, true_label, predicted_label — dung truc tiep
    y_true = df["true_label"].values
    y_pred = df["predicted_label"].values
    return y_true, y_pred, df

# ---------------------------------------------------------------------------
# 2. TINH METRICS
# ---------------------------------------------------------------------------
def get_metrics(y_true, y_pred):
    return dict(
        accuracy         = accuracy_score(y_true, y_pred),
        macro_f1         = f1_score(y_true, y_pred, average="macro",    zero_division=0),
        weighted_f1      = f1_score(y_true, y_pred, average="weighted", zero_division=0),
        macro_precision  = precision_score(y_true, y_pred, average="macro", zero_division=0),
        macro_recall     = recall_score(y_true, y_pred, average="macro",    zero_division=0),
        f1_neg           = f1_score(y_true, y_pred, labels=[0], average=None, zero_division=0)[0],
        f1_neu           = f1_score(y_true, y_pred, labels=[1], average=None, zero_division=0)[0],
        f1_pos           = f1_score(y_true, y_pred, labels=[2], average=None, zero_division=0)[0],
    )

def compute_all():
    print("=" * 65)
    print("  [1] TINH METRICS V2 — 3 SEEDS x 2 MODELS x 6 DATASETS")
    print("=" * 65)

    records  = []
    cm_dict  = {}   # (model, dataset) -> cm cua seed 42

    for seed in SEEDS:
        for model in MODELS:
            for dataset in DATASETS:
                y_true, y_pred, df = load_preds_by_id(model, seed, dataset)
                if y_true is None:
                    print(f"  [SKIP] {model} seed{seed} {dataset}")
                    continue

                m = get_metrics(y_true, y_pred)
                records.append({"seed": seed, "model": model, "dataset": dataset,
                                 "n_samples": len(df), **m})

                if seed == 42:
                    cm_dict[(model, dataset)] = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
                    print(f"  [{model:8s}][seed={seed}] {dataset:12s} : "
                          f"Macro-F1={m['macro_f1']:.4f} | Acc={m['accuracy']:.4f}")

    df_all = pd.DataFrame(records)

    # --- CSV chi tiet ---
    out_detail = os.path.join(OUT, "all_seeds_metrics_detailed.csv")
    df_all.to_csv(out_detail, index=False, encoding="utf-8-sig")
    print(f"\n  -> Saved: {out_detail}")

    # --- Mean +- Std ---
    grouped = df_all.groupby(["dataset", "model"]).agg(
        n_seeds         = ("seed", "count"),
        n_samples       = ("n_samples", "first"),
        acc_mean        = ("accuracy", "mean"),
        acc_std         = ("accuracy", "std"),
        f1_macro_mean   = ("macro_f1", "mean"),
        f1_macro_std    = ("macro_f1", "std"),
        f1_weighted_mean= ("weighted_f1", "mean"),
        f1_weighted_std = ("weighted_f1", "std"),
        precision_mean  = ("macro_precision", "mean"),
        recall_mean     = ("macro_recall", "mean"),
        f1_neg_mean     = ("f1_neg", "mean"),
        f1_neu_mean     = ("f1_neu", "mean"),
        f1_pos_mean     = ("f1_pos", "mean"),
    ).reset_index()

    summary_rows = []
    for d in DATASETS:
        bl = grouped[(grouped["dataset"] == d) & (grouped["model"] == "Baseline")].iloc[0]
        pr = grouped[(grouped["dataset"] == d) & (grouped["model"] == "Proposed")].iloc[0]
        delta = pr["f1_macro_mean"] - bl["f1_macro_mean"]
        summary_rows.append({
            "dataset"               : d,
            "n_samples"             : int(bl["n_samples"]),
            "baseline_macro_f1"     : f"{bl['f1_macro_mean']:.4f} +- {bl['f1_macro_std']:.4f}",
            "baseline_weighted_f1"  : f"{bl['f1_weighted_mean']:.4f} +- {bl['f1_weighted_std']:.4f}",
            "baseline_acc"          : f"{bl['acc_mean']:.4f} +- {bl['acc_std']:.4f}",
            "proposed_macro_f1"     : f"{pr['f1_macro_mean']:.4f} +- {pr['f1_macro_std']:.4f}",
            "proposed_weighted_f1"  : f"{pr['f1_weighted_mean']:.4f} +- {pr['f1_weighted_std']:.4f}",
            "proposed_acc"          : f"{pr['acc_mean']:.4f} +- {pr['acc_std']:.4f}",
            "delta_macro_f1"        : round(delta, 4),
        })

    df_summary = pd.DataFrame(summary_rows)
    out_sum = os.path.join(OUT, "seed_results_mean_std.csv")
    df_summary.to_csv(out_sum, index=False, encoding="utf-8-sig")
    print(f"  -> Saved: {out_sum}")

    return df_all, grouped, df_summary, cm_dict

# ---------------------------------------------------------------------------
# 3. BIEU DO F1 THEO MUC NHIEU (Mean +- Std, error bars)
# ---------------------------------------------------------------------------
def plot_noise_curve(grouped):
    print("\n  [2] Ve duong cong F1 theo muc nhieu (voi error bars)...")

    noise_sets = ["test", "noise_10", "noise_30", "noise_50"]
    noise_pct  = [0, 10, 30, 50]
    colors     = {"Baseline": "#3498db", "Proposed": "#e67e22"}

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

    # --- (a) Line + errorbar ---
    ax = axes[0]
    for model in MODELS:
        means, stds = [], []
        for s in noise_sets:
            row = grouped[(grouped["dataset"] == s) & (grouped["model"] == model)]
            if row.empty:
                means.append(None); stds.append(None)
                continue
            means.append(row.iloc[0]["f1_macro_mean"])
            stds.append(row.iloc[0]["f1_macro_std"])

        x_ok  = [x for x, m in zip(noise_pct, means) if m is not None]
        y_ok  = [m for m in means if m is not None]
        e_ok  = [e for e in stds  if e is not None]

        ax.errorbar(x_ok, y_ok, yerr=e_ok, fmt="o-", color=colors[model],
                    linewidth=2.5, markersize=8, capsize=5, capthick=1.5,
                    label=f"{model} (3-seed mean ± std)", zorder=3)
        for x, y, e in zip(x_ok, y_ok, e_ok):
            oy = 10 if model == "Proposed" else -16
            ax.annotate(f"{y:.4f}\n(±{e:.3f})", (x, y),
                        textcoords="offset points", xytext=(0, oy),
                        ha="center", fontsize=8.5, fontweight="bold",
                        color=colors[model])

    ax.set_xticks(noise_pct)
    ax.set_xticklabels(["0%\n(test gốc)", "10%\n(noise_10)", "30%\n(noise_30)", "50%\n(noise_50)"], fontsize=10)
    ax.set_ylim(0.80, 0.90)
    ax.set_xlabel("Mức độ nhiễu Teencode (%)", fontsize=12)
    ax.set_ylabel("Macro F1-score (Trung bình ± Độ lệch chuẩn, 3 seed)", fontsize=11)
    ax.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax.set_axisbelow(True)
    ax.legend(fontsize=10, loc="lower left")
    ax.set_title("Đường cong Macro F1 theo mức độ nhiễu Teencode\n(Trung bình ± Độ lệch chuẩn qua 3 seed: 42, 123, 456)",
                 fontsize=12, fontweight="bold")

    # --- (b) Bar chart 6 tap ---
    ax2 = axes[1]
    x     = np.arange(len(DATASETS))
    width = 0.35
    bl_means = [grouped[(grouped["dataset"]==d) & (grouped["model"]=="Baseline")].iloc[0]["f1_macro_mean"] for d in DATASETS]
    bl_stds  = [grouped[(grouped["dataset"]==d) & (grouped["model"]=="Baseline")].iloc[0]["f1_macro_std"]  for d in DATASETS]
    pr_means = [grouped[(grouped["dataset"]==d) & (grouped["model"]=="Proposed")].iloc[0]["f1_macro_mean"] for d in DATASETS]
    pr_stds  = [grouped[(grouped["dataset"]==d) & (grouped["model"]=="Proposed")].iloc[0]["f1_macro_std"]  for d in DATASETS]

    bars1 = ax2.bar(x - width/2, bl_means, width, yerr=bl_stds, capsize=4,
                    label="Baseline", color="#3498db", edgecolor="white", zorder=3)
    bars2 = ax2.bar(x + width/2, pr_means, width, yerr=pr_stds, capsize=4,
                    label="Proposed", color="#e67e22", edgecolor="white", zorder=3)
    for bar, v in zip(bars1, bl_means):
        ax2.text(bar.get_x()+bar.get_width()/2, v-0.06, f"{v:.3f}",
                 ha="center", va="top", fontsize=8, color="white", fontweight="bold")
    for bar, v in zip(bars2, pr_means):
        ax2.text(bar.get_x()+bar.get_width()/2, v-0.06, f"{v:.3f}",
                 ha="center", va="top", fontsize=8, color="white", fontweight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels([DATASET_SHORT[d] for d in DATASETS], fontsize=9)
    ax2.set_ylim(0.55, 0.98)
    ax2.set_ylabel("Macro F1-score", fontsize=12)
    ax2.yaxis.grid(True, linestyle="--", alpha=0.6)
    ax2.set_axisbelow(True)
    ax2.legend(fontsize=11)
    ax2.set_title("Macro F1 trên 6 tập kiểm tra (3 seed)\nBaseline vs Đề xuất",
                  fontsize=12, fontweight="bold")

    fig.suptitle("Kết quả toàn diện: PhoBERT + Chuẩn hóa Teencode",
                 fontsize=14, fontweight="bold", y=0.98)
    fig.tight_layout()
    out = os.path.join(OUT, "f1_noise_curve_3seeds.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved: {out}")

# ---------------------------------------------------------------------------
# 4. BANG KET QUA CHINH (anh)
# ---------------------------------------------------------------------------
def plot_main_table(df_summary):
    print("  [3] Ve bang ket qua chinh...")

    fig, ax = plt.subplots(figsize=(16, 4.5))
    ax.axis("off")

    headers = [
        "Tập kiểm thử", "Số mẫu",
        "Baseline Macro-F1\n(TB ± ĐLC, 3 seed)",
        "Đề xuất Macro-F1\n(TB ± ĐLC, 3 seed)",
        "Chênh lệch Macro-F1\n(Đề xuất - Baseline)"
    ]
    rows = []
    for _, r in df_summary.iterrows():
        delta = r["delta_macro_f1"]
        sign  = "+" if delta > 0 else ""
        rows.append([
            DATASET_DISPLAY[r["dataset"]],
            f"{r['n_samples']:,}",
            r["baseline_macro_f1"],
            r["proposed_macro_f1"],
            f"{sign}{delta:.4f}",
        ])

    tbl = ax.table(cellText=rows, colLabels=headers, cellLoc="center", loc="center")
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(10.5)
    tbl.scale(1, 1.75)

    for j in range(len(headers)):
        tbl[(0, j)].set_facecolor("#1f497d")
        tbl[(0, j)].set_text_props(color="white", fontweight="bold")
    for i in range(1, len(rows)+1):
        for j in range(len(headers)):
            tbl[(i, j)].set_facecolor("#f0f4f8" if i%2==0 else "white")
        delta_val = float(rows[i-1][4])
        tbl[(i, 4)].set_facecolor("#d4edda" if delta_val > 0 else "#f8d7da")
        tbl[(i, 4)].set_text_props(
            color="#155724" if delta_val > 0 else "#721c24",
            fontweight="bold"
        )

    ax.set_title("BẢNG KẾT QUẢ CHÍNH THỰC NGHIỆM QUA 3 SEED (42, 123, 456)\n"
                 "Phân tích: Ní 3 (Sơn) — feat/evaluation",
                 fontsize=13, fontweight="bold", pad=20)
    fig.tight_layout()
    out = os.path.join(OUT, "main_results_table_3seeds.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved: {out}")

# ---------------------------------------------------------------------------
# 5. CONFUSION MATRICES (seed 42, 2 model x 6 tap = 2 figure)
# ---------------------------------------------------------------------------
def plot_confusion_matrices(cm_dict):
    print("  [4] Ve Confusion Matrices...")
    cmaps = {"Baseline": "Blues", "Proposed": "Greens"}

    for model in MODELS:
        fig, axes = plt.subplots(2, 3, figsize=(15, 9))
        for ax, dataset in zip(axes.flatten(), DATASETS):
            key = (model, dataset)
            if key not in cm_dict:
                ax.set_visible(False)
                continue
            cm = cm_dict[key]
            tp = cm.diagonal()
            denom = cm.sum(axis=1) + cm.sum(axis=0)
            mac_f1 = np.mean(np.where(denom > 0, 2 * tp / denom, 0.0))
            acc = cm.diagonal().sum() / cm.sum()
            sns.heatmap(cm, annot=True, fmt="d", cmap=cmaps[model],
                        xticklabels=LABEL_SHORT, yticklabels=LABEL_SHORT,
                        ax=ax, linewidths=0.5, linecolor="white")
            ax.set_title(f"{DATASET_SHORT[dataset]}\nĐộ chính xác={acc:.3f}  Macro-F1={mac_f1:.3f}",
                         fontsize=10.5, fontweight="bold")
            ax.set_xlabel("Nhãn dự đoán", fontsize=9.5)
            ax.set_ylabel("Nhãn thật", fontsize=9.5)
        model_vi = "Baseline" if model == "Baseline" else "Đề xuất"
        fig.suptitle(f"Ma trận nhầm lẫn — Mô hình {model_vi} (Seed 42)",
                     fontsize=14, fontweight="bold", y=0.99)
        fig.tight_layout()
        out = os.path.join(OUT, f"confusion_matrices_{model}.png")
        fig.savefig(out, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"  -> Saved: {out}")

# ---------------------------------------------------------------------------
# MAIN
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    df_all, grouped, df_summary, cm_dict = compute_all()
    plot_noise_curve(grouped)
    plot_main_table(df_summary)
    plot_confusion_matrices(cm_dict)
    print("\n" + "=" * 65)
    print("  HOAN THANH! Ket qua tai: evaluation/01_metrics/")
    print("=" * 65)
