"""
evaluation/02_error_analysis/error_analysis.py
-----------------------------------------------
Nhanh feat/evaluation (Ni 3 - Son)  —  CN 22/11

Nhiem vu:
  - Dung cot 'replacements' de xem cau sai co teencode bi sot khong
  - Phan loai loi: mia mai, phu dinh kep, ngu canh thieu
  - Chi su dung du lieu v2 (seed-based files)
  - Xuat danh sach cau sai gui Ni 1
"""

import os, ast, re
import pandas as pd
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns

matplotlib.rcParams["font.family"] = ["DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PRED = os.path.join(BASE, "model_outputs")
OUT  = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)

SEEDS  = [42, 123, 456]
MODELS = ["baseline", "proposed"]
LABEL_MAP = {0: "Negative", 1: "Neutral", 2: "Positive"}

# ===========================================================================
# UTILS — Phan loai loi
# ===========================================================================
IRONY_PATTERNS = [
    r'(=\)|\)\)|:v|:3|:>|haha|hehe|hihi|he+|🤣|😂|😏|😒|🙄|😑|😐)',
    r'\b(hay\s+(đấy|nhỉ|lắm|thật|ghê|vậy)|đỉnh\s+(thật|vậy|ghê|quá)|giỏi\s+(thật|ghê|lắm)|'
    r'thông\s+minh\s+(quá|thật|vậy)|tuyệt\s+(vời\s+quá|thật)|xịn\s+(ghê|thật|lắm))\b',
    r'\b(nói\s+thì|nghe\s+thì|nhìn\s+thì).*(hay|tốt|đẹp|ổn)',
    r'\b(ai\s+ngờ|không\s+ngờ|bất\s+ngờ)\b',
    r'\b(chưa\s+bao\s+giờ\s+thấy).*(hay|tốt|giỏi|đỉnh)',
    r'\b(mình\s+không\s+hiểu\s+sao\s+có\s+người)\b',
    r'^(dạ|ừ|uh|oke|okay)[,.]?\s*(em|anh|mình|tôi)?\s*(nghèo|dốt|ngu|tệ|lười)',
    r'\?(.*)(được\s+gì|làm\s+được|hiểu\s+gì|biết\s+gì)',
    r':\)+|:\s*D\b',
    r'\b(spill|tea|cap\s+xong|ngồi\s+đơ|plot\s+twist)\b',
]

NEG_DOUBLE_PATTERNS = [
    r'\b(không\s+phải\s+không|chẳng\s+phải\s+chẳng|không\s+ai\s+không)\b',
    r'\b(không\s+hề\s+không|không\s+bao\s+giờ\s+không)\b',
    r'\b(ko\s+phai\s+ko|kg\s+phai\s+kg)\b',
    r'\b(ai\s+chê\s+thì\s+thôi|chê\s+thì\s+thôi)\b',
    r'\b(không\s+phải\s+là\s+không|chẳng\s+phải\s+là)\b',
    r'\b(không\s+sao[,.]?\s+chỉ\s+là)\b',
]

CONTEXT_MISSING_PATTERNS = [
    r'^[a-zA-ZÀ-ỹ\s]{1,15}$',
    r'^(okay|ok|oke|fine|sure|yep|no|yes|có|ko|k|r|um|uh|ờ|ừ|đúng|sai)\.?$',
    r'^[a-zA-Z\s]+$',
    r'^\S+(\s\S+)?$',
]

def classify_error(row):
    """Phan loai loai loi tu comment goc."""
    text = str(row.get("comment", "")).lower()
    categories = []

    if any(re.search(p, text, re.IGNORECASE) for p in IRONY_PATTERNS):
        categories.append("mia_mai_sarcasm")

    if any(re.search(p, text, re.IGNORECASE) for p in NEG_DOUBLE_PATTERNS):
        categories.append("phu_dinh_kep")

    if any(re.search(p, text, re.IGNORECASE) for p in CONTEXT_MISSING_PATTERNS):
        categories.append("ngu_canh_thieu")

    reps = row.get("replacements", "[]")
    if isinstance(reps, str):
        try:
            reps_list = ast.literal_eval(reps)
        except Exception:
            reps_list = []
    elif isinstance(reps, list):
        reps_list = reps
    else:
        reps_list = []

    has_rep = len(reps_list) > 0

    if not categories:
        if has_rep:
            categories.append("teencode_phuc_tap")
        else:
            categories.append("other")

    return "|".join(categories), has_rep, reps_list


# ===========================================================================
# 1. LOAD DU LIEU V2 — DUNG SEED-BASED FILES
# ===========================================================================
def load_all_preds_v2():
    """
    Load tat ca prediction files v2 (seed-based, 448 test + 56 teencode).
    Tra ve dict: {(model, dataset, seed): DataFrame}
    """
    preds = {}
    datasets = ["test", "teencode"]

    for model in MODELS:
        for dataset in datasets:
            frames = []
            for seed in SEEDS:
                fname = f"{model}_model_seed{seed}_{dataset}_predictions.csv"
                fpath = os.path.join(PRED, fname)
                if not os.path.exists(fpath):
                    print(f"  [SKIP] Khong tim thay: {fname}")
                    continue
                df = pd.read_csv(fpath)
                df["seed"] = seed
                frames.append(df)

            if frames:
                # Dung seed 42 lam representative (nhu trong compute_all_metrics)
                seed42_path = os.path.join(PRED, f"{model}_model_seed42_{dataset}_predictions.csv")
                if os.path.exists(seed42_path):
                    preds[(model.capitalize(), dataset)] = pd.read_csv(seed42_path)
                else:
                    preds[(model.capitalize(), dataset)] = frames[0]

    return preds


# ===========================================================================
# 2. PHAN TICH SAI SO
# ===========================================================================
def analyze_errors(df, model_name, set_name):
    errors = df[df["true_label"] != df["predicted_label"]].copy()
    errors["true_name"] = errors["true_label"].map(LABEL_MAP)
    errors["pred_name"] = errors["predicted_label"].map(LABEL_MAP)
    errors["error_type"] = errors["true_name"] + " -> " + errors["pred_name"]

    errors[["error_category", "has_replacement", "replacements_list"]] = \
        errors.apply(lambda r: pd.Series(classify_error(r)), axis=1)

    errors["teencode_missed"] = (
        errors.get("is_teencode", pd.Series([False]*len(errors))) == True
    ) & (errors["has_replacement"] == False)

    return errors


def run_error_analysis():
    print("=" * 65)
    print(" ERROR ANALYSIS — V2 DATA — SEED 42 (REPRESENTATIVE)")
    print("=" * 65)

    preds = load_all_preds_v2()

    if not preds:
        print("  [ERROR] Khong tim thay file prediction nao!")
        return None, None

    all_errors = []
    summary_rows = []

    for (model, set_name), df_pred in preds.items():
        errors = analyze_errors(df_pred, model, set_name)
        errors["model"]    = model
        errors["test_set"] = set_name
        all_errors.append(errors)

        n_total  = len(df_pred)
        n_err    = len(errors)
        n_missed = int(errors["teencode_missed"].sum()) if "teencode_missed" in errors.columns else 0

        cat_counts = {}
        for cats in errors["error_category"]:
            for c in cats.split("|"):
                cat_counts[c] = cat_counts.get(c, 0) + 1

        summary_rows.append({
            "model": model, "test_set": set_name,
            "n_total": n_total, "n_errors": n_err,
            "error_rate_%": round(n_err / n_total * 100, 2) if n_total > 0 else 0,
            "n_teencode_missed": n_missed,
            **{f"n_{k}": v for k, v in cat_counts.items()}
        })

        print(f"\n  [{model}] {set_name}: {n_err}/{n_total} errors "
              f"({n_err/n_total*100:.1f}%)")
        print(f"    Teencode bi sot trong loi: {n_missed}")
        for cat, cnt in sorted(cat_counts.items(), key=lambda x: -x[1]):
            print(f"    - {cat}: {cnt}")

    combined = pd.concat(all_errors, ignore_index=True)

    # --- Save chi tiet ---
    cols_save = ["model", "test_set", "id", "comment", "true_name", "pred_name",
                 "error_type", "error_category", "confidence",
                 "has_replacement", "replacements", "teencode_missed",
                 "category", "is_teencode"]
    cols_save = [c for c in cols_save if c in combined.columns]
    out_detail = os.path.join(OUT, "error_detail_all.csv")
    combined[cols_save].to_csv(out_detail, index=False, encoding="utf-8-sig")
    print(f"\n  -> Saved detail: {out_detail}")

    # --- Save summary ---
    df_summary = pd.DataFrame(summary_rows)
    out_summary = os.path.join(OUT, "error_summary.csv")
    df_summary.to_csv(out_summary, index=False, encoding="utf-8-sig")
    print(f"  -> Saved summary: {out_summary}")

    # --- Danh sach cau sai GUI NI 1 (chi test + teencode, v2 data) ---
    for_ni1_cols = ["model", "test_set", "id", "comment", "true_name", "pred_name",
                    "error_category", "confidence", "replacements", "is_teencode"]
    for_ni1_cols = [c for c in for_ni1_cols if c in combined.columns]
    out_ni1 = os.path.join(OUT, "error_list_for_ni1.csv")
    combined[for_ni1_cols].sort_values(
        ["test_set", "model", "error_category"]
    ).to_csv(out_ni1, index=False, encoding="utf-8-sig")
    print(f"  -> Saved list for Ni 1: {out_ni1}")
    print(f"     (Tong so cau sai: {len(combined)}, tu v2 data seed42)")

    return combined, df_summary


# ===========================================================================
# 3. BIEU DO
# ===========================================================================
def plot_error_charts(combined, df_summary):
    print("\n  Ve bieu do error analysis...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # --- (a) Error rate per model & set ---
    ax = axes[0]
    pivot = df_summary.pivot(index="test_set", columns="model",
                             values="error_rate_%").fillna(0)
    pivot.plot(kind="bar", ax=ax, color=["#3498db", "#e67e22"],
               edgecolor="white", rot=20)
    ax.set_title("Error Rate (%) by Model & Test Set",
                 fontsize=11, fontweight="bold")
    ax.set_ylabel("Error Rate (%)")
    ax.set_xlabel("")
    ax.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax.set_axisbelow(True)
    ax.legend(title="Model", fontsize=9)
    for container in ax.containers:
        ax.bar_label(container, fmt="%.1f%%", fontsize=8, padding=2)

    # --- (b) Error category breakdown ---
    ax2 = axes[1]
    cat_all = {}
    for cats in combined["error_category"]:
        for c in str(cats).split("|"):
            cat_all[c] = cat_all.get(c, 0) + 1
    df_cat = pd.DataFrame(list(cat_all.items()),
                          columns=["category", "count"]).sort_values("count", ascending=True)
    colors_cat = plt.cm.Set2(np.linspace(0, 1, len(df_cat)))
    df_cat.plot.barh(x="category", y="count", ax=ax2,
                     color=colors_cat, legend=False)
    ax2.set_title("Error Category Distribution\n(All Models & Sets)",
                  fontsize=11, fontweight="bold")
    ax2.set_xlabel("Count")
    ax2.set_ylabel("")
    ax2.xaxis.grid(True, linestyle="--", alpha=0.5)
    ax2.set_axisbelow(True)
    for i, v in enumerate(df_cat["count"]):
        ax2.text(v + 0.3, i, str(v), va="center", fontsize=9)

    # --- (c) Error types pie ---
    ax3 = axes[2]
    err_type_counts = combined["error_type"].value_counts()
    wedge_colors = plt.cm.Paired(np.linspace(0, 1, len(err_type_counts)))
    ax3.pie(err_type_counts.values,
            labels=err_type_counts.index,
            colors=wedge_colors,
            autopct="%1.1f%%",
            startangle=90,
            pctdistance=0.75,
            wedgeprops={"edgecolor": "white", "linewidth": 1.5})
    ax3.set_title("Error Types Distribution\n(True -> Predicted)",
                  fontsize=11, fontweight="bold")

    fig.suptitle("Error Analysis — PhoBERT Teencode Sentiment (v2 data, seed42)",
                 fontsize=14, fontweight="bold", y=1.01)
    fig.tight_layout()
    out = os.path.join(OUT, "error_analysis_charts.png")
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> Saved: {out}")

    # --- Confidence distribution ---
    fig2, axes2 = plt.subplots(1, 2, figsize=(13, 5))
    conf_files = [
        ("Baseline", os.path.join(PRED, "baseline_model_seed42_test_predictions.csv")),
        ("Proposed", os.path.join(PRED, "proposed_model_seed42_test_predictions.csv")),
    ]
    for idx, (model, fpath) in enumerate(conf_files):
        ax = axes2[idx]
        if not os.path.exists(fpath):
            ax.set_title(f"{model} — File khong ton tai")
            continue
        df_pred = pd.read_csv(fpath)
        correct = df_pred[df_pred["true_label"] == df_pred["predicted_label"]]["confidence"]
        wrong   = df_pred[df_pred["true_label"] != df_pred["predicted_label"]]["confidence"]
        ax.hist(correct, bins=20, alpha=0.65, color="#2ecc71", label=f"Correct (n={len(correct)})")
        ax.hist(wrong,   bins=20, alpha=0.65, color="#e74c3c", label=f"Wrong   (n={len(wrong)})")
        ax.set_title(f"Confidence Distribution — {model}", fontsize=11, fontweight="bold")
        ax.set_xlabel("Confidence Score")
        ax.set_ylabel("Count")
        ax.legend(fontsize=9)
        ax.yaxis.grid(True, linestyle="--", alpha=0.5)
        ax.set_axisbelow(True)
    fig2.suptitle("Prediction Confidence: Correct vs Wrong (seed42, v2 data)",
                  fontsize=13, fontweight="bold", y=1.01)
    fig2.tight_layout()
    out2 = os.path.join(OUT, "confidence_distribution.png")
    fig2.savefig(out2, dpi=180, bbox_inches="tight")
    plt.close(fig2)
    print(f"  -> Saved: {out2}")

    # --- Error rate comparison (noise levels) ---
    noise_preds = {
        "test (0%)": "baseline_model_seed42_test_predictions.csv",
        "noise_10 (10%)": "baseline_model_seed42_noise_10_predictions.csv",
        "noise_30 (30%)": "baseline_model_seed42_noise_30_predictions.csv",
        "noise_50 (50%)": "baseline_model_seed42_noise_50_predictions.csv",
    }
    noise_preds_pr = {
        "test (0%)": "proposed_model_seed42_test_predictions.csv",
        "noise_10 (10%)": "proposed_model_seed42_noise_10_predictions.csv",
        "noise_30 (30%)": "proposed_model_seed42_noise_30_predictions.csv",
        "noise_50 (50%)": "proposed_model_seed42_noise_50_predictions.csv",
    }

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    labels = list(noise_preds.keys())
    bl_err_rates, pr_err_rates = [], []
    for lbl, fname in noise_preds.items():
        fpath = os.path.join(PRED, fname)
        if os.path.exists(fpath):
            df = pd.read_csv(fpath)
            bl_err_rates.append(round((df["true_label"] != df["predicted_label"]).mean() * 100, 2))
        else:
            bl_err_rates.append(0)
    for lbl, fname in noise_preds_pr.items():
        fpath = os.path.join(PRED, fname)
        if os.path.exists(fpath):
            df = pd.read_csv(fpath)
            pr_err_rates.append(round((df["true_label"] != df["predicted_label"]).mean() * 100, 2))
        else:
            pr_err_rates.append(0)

    x = np.arange(len(labels))
    width = 0.35
    bars1 = ax3.bar(x - width/2, bl_err_rates, width, label="Baseline", color="#3498db", edgecolor="white")
    bars2 = ax3.bar(x + width/2, pr_err_rates, width, label="Proposed", color="#e67e22", edgecolor="white")
    ax3.set_xticks(x)
    ax3.set_xticklabels(labels, fontsize=10)
    ax3.set_ylabel("Error Rate (%)")
    ax3.set_title("Error Rate theo muc do nhieu (Seed 42, v2 data)",
                  fontsize=12, fontweight="bold")
    ax3.yaxis.grid(True, linestyle="--", alpha=0.5)
    ax3.set_axisbelow(True)
    ax3.legend(fontsize=10)
    for bar in bars1:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
    for bar in bars2:
        ax3.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.2,
                 f"{bar.get_height():.1f}%", ha="center", va="bottom", fontsize=9)
    fig3.tight_layout()
    out3 = os.path.join(OUT, "error_rate_comparison.png")
    fig3.savefig(out3, dpi=180, bbox_inches="tight")
    plt.close(fig3)
    print(f"  -> Saved: {out3}")


# ===========================================================================
# MAIN
# ===========================================================================
if __name__ == "__main__":
    combined, df_summary = run_error_analysis()
    if combined is not None:
        plot_error_charts(combined, df_summary)
    print("\n" + "=" * 65)
    print("  DONE! Ket qua tai: evaluation/02_error_analysis/")
    print("=" * 65)
