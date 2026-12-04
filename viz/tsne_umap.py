"""
Trực quan hóa không gian biểu diễn câu của PhoBERT bằng t-SNE và UMAP
(Baseline so với Đề xuất), cùng độ ổn định của biểu diễn khi có nhiễu teencode.

Mỗi câu được PhoBERT (đã fine-tune) biến thành một vector 768 chiều: vector của token
<s> ở lớp cuối. t-SNE/UMAP ép vector đó xuống 2 chiều để vẽ: mỗi chấm là một câu.

------------------------------------------------------------------------------------
CHẠY TRÊN GOOGLE COLAB (Runtime > Change runtime type > T4 GPU):

    from google.colab import drive
    drive.mount('/content/drive')

    !git clone https://github.com/duongtienchien/phobert-teencode-sentiment
    %cd phobert-teencode-sentiment
    !pip install -q umap-learn plotly kaleido
    !plotly_get_chrome -y          # để xuất được PNG (nếu lỗi vẫn có file HTML)

    !python viz/tsne_umap.py --ckpt-dir "/content/drive/MyDrive/Hoc may nang cao"

--ckpt-dir là thư mục chứa baseline_model_seed42/ và proposed_model_seed42/
(mỗi thư mục có model.safetensors, config.json, vocab.txt, bpe.codes...).
Không cần tải thư mục con checkpoint-xxxx.

Mất khoảng 5-10 phút trên GPU. Kết quả nằm trong viz/outputs/tsne_umap/:
    16_tsne_theo_nhan.*         t-SNE tô màu theo nhãn, Baseline | Đề xuất
    17_umap_theo_nhan.*         UMAP tô màu theo nhãn
    18_tsne_cau_teencode.*      t-SNE, chỉ làm nổi các câu có teencode thật
    19_on_dinh_bieu_dien.*      vector của câu có thay đổi bao nhiêu khi bị chèn teencode
    toa_do_2d.csv               tọa độ 2D của mọi câu -> dashboard đọc file này, không cần GPU
    chi_so.json                 các chỉ số (silhouette, độ ổn định) để ghi vào báo cáo
------------------------------------------------------------------------------------
"""
import argparse
import json
import os
import sys
import textwrap

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eda_charts as ec  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "v2")
OUT = os.path.join(ROOT, "viz", "outputs", "tsne_umap")

# Mỗi mô hình đọc đúng cột mà nó đã được train (giống train_model_extended.py)
MODELS = {
    "Baseline": ("baseline_model_seed{seed}", "text_raw_segmented"),
    "Đề xuất": ("proposed_model_seed{seed}", "text_normalized_segmented"),
}
MODEL_COLORS = {"Baseline": ec.VERSION_COLORS["Gốc"], "Đề xuất": ec.VERSION_COLORS["Chuẩn hóa"]}
LABELS = [ec.LABEL_NAMES[i] for i in range(3)]


# ----------------------------------------------------------------------------
# 1. Lấy vector biểu diễn từ PhoBERT
# ----------------------------------------------------------------------------
def load_model(path, device):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    if not os.path.exists(os.path.join(path, "config.json")):
        raise FileNotFoundError(f"Không thấy checkpoint ở: {path}\n"
                                f"Kiểm tra lại --ckpt-dir (thư mục phải chứa config.json, model.safetensors).")
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    return tok, model


def embed(tok, model, texts, device, batch_size=32, max_length=128):
    """Trả về (vector <s> lớp cuối [n, 768], nhãn dự đoán [n], độ tin cậy [n])."""
    import torch
    vecs, preds, confs = [], [], []
    texts = [str(t) for t in texts]
    for i in range(0, len(texts), batch_size):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**enc, output_hidden_states=True)
        vecs.append(out.hidden_states[-1][:, 0].float().cpu().numpy())
        prob = torch.softmax(out.logits.float(), dim=-1).cpu().numpy()
        preds.append(prob.argmax(1))
        confs.append(prob.max(1))
    return np.vstack(vecs), np.concatenate(preds), np.concatenate(confs)


# ----------------------------------------------------------------------------
# 2. Giảm chiều
# ----------------------------------------------------------------------------
def run_tsne(x, seed):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    x50 = PCA(n_components=min(50, x.shape[0] - 1, x.shape[1]), random_state=seed).fit_transform(x)
    perplexity = min(30, max(5, (x.shape[0] - 1) // 3))
    return TSNE(n_components=2, perplexity=perplexity, init="pca", learning_rate="auto",
                random_state=seed).fit_transform(x50)


def run_umap(x, seed):
    try:
        import umap
    except ImportError:
        print("   (chưa cài umap-learn -> bỏ qua UMAP; cài bằng: pip install umap-learn)")
        return None
    return umap.UMAP(n_components=2, n_neighbors=15, min_dist=0.1, metric="cosine",
                     random_state=seed).fit_transform(x)


def silhouette(x, labels):
    """Độ tách cụm theo nhãn, tính trên vector GỐC 768 chiều (không phải trên hình 2D).
    Từ -1 đến 1, càng cao thì các câu cùng nhãn càng gần nhau, khác nhãn càng xa."""
    from sklearn.metrics import silhouette_score
    return float(silhouette_score(x, labels, metric="cosine"))


# ----------------------------------------------------------------------------
# 3. Biểu đồ
# ----------------------------------------------------------------------------
def _hover(df):
    wrap = lambda s: "<br>".join(textwrap.wrap(str(s), 60)) or "(trống)"
    return [
        f"{wrap(r.comment)}<br><br>Nhãn: <b>{r.label_name}</b> · Dự đoán: <b>{r.pred_name}</b> "
        f"({100 * r.conf:.0f}%)" + (f"<br>Teencode: {r.replacements}" if r.is_teencode else "")
        for r in df.itertuples()
    ]


def _axes(fig):
    fig.update_xaxes(showticklabels=False, showgrid=False, title=None)
    fig.update_yaxes(showticklabels=False, showgrid=False, title=None)


def fig_by_label(coords, method, metrics):
    """Hai bản đồ cạnh nhau, tô màu theo nhãn thật; dấu X = mô hình đoán sai."""
    names, seen = list(MODELS), set()
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.04, subplot_titles=[
        f"{m} · silhouette {metrics[m]['silhouette']:.3f} · đúng {100 * metrics[m]['accuracy']:.1f}%"
        for m in names])
    for c, m in enumerate(names, start=1):
        d = coords[(coords["model"] == m) & (coords["method"] == method)]
        for lab in LABELS:
            for correct in (True, False):
                s = d[(d["label_name"] == lab) & (d["correct"] == correct)]
                if s.empty:
                    continue
                fig.add_scatter(
                    row=1, col=c, x=s["x"], y=s["y"], mode="markers",
                    name=lab if correct else f"{lab} (đoán sai)",
                    legendgroup=f"{lab}{correct}", showlegend=f"{lab}{correct}" not in seen,
                    marker=dict(color=ec.LABEL_COLORS[lab], size=7 if correct else 9,
                                symbol="circle" if correct else "x-thin",
                                opacity=0.75 if correct else 1,
                                line=dict(width=0.5 if correct else 2,
                                          color="white" if correct else ec.LABEL_COLORS[lab])),
                    hovertext=_hover(s), hoverinfo="text")
                seen.add(f"{lab}{correct}")
    _axes(fig)
    fig.update_annotations(font=dict(size=13, color=ec.INK))
    gain = metrics["Đề xuất"]["silhouette"] - metrics["Baseline"]["silhouette"]
    verb = "tách cụm rõ hơn" if gain > 0 else "không tách cụm rõ hơn"
    fig = ec.style(fig, f"{method}: biểu diễn câu của mô hình Đề xuất {verb} Baseline",
                   "Mỗi chấm là một câu trong tập test, tô màu theo nhãn thật · dấu X là câu mô hình đoán sai · "
                   "trục không mang ý nghĩa, chỉ khoảng cách giữa các chấm có ý nghĩa", height=560)
    fig.update_layout(legend=dict(yanchor="top", y=-0.02, xanchor="center", x=0.5), margin=dict(b=70))
    return fig


def fig_teencode(coords, method, metrics):
    """Cùng bản đồ, nhưng chỉ làm nổi các câu có teencode thật để xem chúng rơi vào cụm nào."""
    names, seen = list(MODELS), set()
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.04, subplot_titles=[
        f"{m} · đúng {metrics[m]['teencode_correct']}/{metrics[m]['teencode_n']} câu teencode"
        for m in names])
    for c, m in enumerate(names, start=1):
        d = coords[(coords["model"] == m) & (coords["method"] == method)]
        bg = d[~d["is_teencode"]]
        fig.add_scatter(row=1, col=c, x=bg["x"], y=bg["y"], mode="markers", name="Câu không có teencode",
                        legendgroup="bg", showlegend=(c == 1), hoverinfo="skip",
                        marker=dict(color=ec.GRID, size=6, line=dict(width=0)))
        for lab in LABELS:
            s = d[d["is_teencode"] & (d["label_name"] == lab)]
            if s.empty:
                continue
            fig.add_scatter(row=1, col=c, x=s["x"], y=s["y"], mode="markers", name=f"Teencode · {lab}",
                            legendgroup=lab, showlegend=lab not in seen,
                            marker=dict(color=ec.LABEL_COLORS[lab], size=11,
                                        symbol=["circle" if k else "x-thin" for k in s["correct"]],
                                        line=dict(width=[1 if k else 2.5 for k in s["correct"]],
                                                  color=["white" if k else ec.LABEL_COLORS[lab] for k in s["correct"]])),
                            hovertext=_hover(s), hoverinfo="text")
            seen.add(lab)
    _axes(fig)
    fig.update_annotations(font=dict(size=13, color=ec.INK))
    fig = ec.style(fig, f"{method}: các câu có teencode thật nằm ở đâu trong không gian biểu diễn",
                   "Chấm màu: câu có teencode (tô theo nhãn thật, dấu X = đoán sai) · chấm xám: các câu còn lại",
                   height=560)
    fig.update_layout(legend=dict(yanchor="top", y=-0.02, xanchor="center", x=0.5), margin=dict(b=70))
    return fig


def fig_stability(stab):
    """Độ tương đồng cosine giữa vector của câu sạch và chính câu đó sau khi bị chèn teencode."""
    fig = go.Figure()
    for m in MODELS:
        s = stab[stab["model"] == m]["cosine"]
        fig.add_box(x=s, name=m, orientation="h", boxmean=True, marker_color=MODEL_COLORS[m],
                    line=dict(width=2), hovertemplate=m + ": %{x:.3f}<extra></extra>")
    fig.update_xaxes(title="Độ tương đồng cosine giữa câu gốc và câu bị chèn teencode (1 = không đổi)")
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(showlegend=False)
    med = stab.groupby("model")["cosine"].median()
    return ec.style(fig, "Khi bị chèn teencode, biểu diễn của mô hình Đề xuất thay đổi ít hơn"
                    if med["Đề xuất"] > med["Baseline"] else
                    "Khi bị chèn teencode, biểu diễn của hai mô hình thay đổi tương đương",
                    f"Tập test_noise_50 · chỉ tính {stab['source_id'].nunique()} câu thật sự bị biến đổi · "
                    f"trung vị: Baseline {med['Baseline']:.3f}, Đề xuất {med['Đề xuất']:.3f}", height=380)


def save(fig, name, width=1200):
    fig.write_html(os.path.join(OUT, f"{name}.html"), include_plotlyjs="cdn")
    try:
        fig.write_image(os.path.join(OUT, f"{name}.png"), width=width, scale=2)
    except Exception as e:  # thiếu Chrome cho kaleido -> vẫn có HTML
        print(f"   (bỏ qua PNG {name}: {str(e).strip().splitlines()[0]} -> chạy: plotly_get_chrome -y)")
    print(f"-> {name}")


# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt-dir", required=True,
                    help="thư mục chứa baseline_model_seedXX/ và proposed_model_seedXX/")
    ap.add_argument("--seed", type=int, default=42, help="dùng checkpoint của seed nào (mặc định 42)")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    import torch
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        print("CẢNH BÁO: không có GPU, sẽ chạy chậm hơn (vẫn chạy được, ~10-20 phút).")
    os.makedirs(OUT, exist_ok=True)

    test = pd.read_csv(os.path.join(DATA, "test.csv"))
    noise = pd.read_csv(os.path.join(DATA, "test_noise_50.csv"))
    noise = noise[noise["n_changes"] > 0]  # chỉ những câu thật sự bị chèn teencode
    test["label_name"] = test["label_id"].map(ec.LABEL_NAMES)
    test["is_teencode"] = test["is_teencode"].astype(bool)
    print(f"Tập test: {len(test)} câu ({test['is_teencode'].sum()} câu có teencode thật) · "
          f"test_noise_50: {len(noise)} câu bị biến đổi · thiết bị: {device}")

    coords, stab, metrics = [], [], {}
    for m, (folder, col) in MODELS.items():
        path = os.path.join(args.ckpt_dir, folder.format(seed=args.seed))
        print(f"\n[{m}] tải {path}")
        tok, model = load_model(path, device)

        print(f"[{m}] lấy vector cho {len(test)} câu test (cột {col})...")
        x, pred, conf = embed(tok, model, test[col], device, args.batch_size)
        correct = pred == test["label_id"].values
        tc = test["is_teencode"].values
        metrics[m] = {"silhouette": silhouette(x, test["label_id"].values),
                      "accuracy": float(correct.mean()),
                      "teencode_n": int(tc.sum()), "teencode_correct": int(correct[tc].sum())}

        print(f"[{m}] lấy vector cho câu bị chèn teencode...")
        xn, _, _ = embed(tok, model, noise[col], device, args.batch_size)
        clean = dict(zip(test["id"], x))
        sims = [float(np.dot(clean[sid], v) / (np.linalg.norm(clean[sid]) * np.linalg.norm(v)))
                for sid, v in zip(noise["source_id"], xn)]
        stab.append(pd.DataFrame({"model": m, "source_id": noise["source_id"].values, "cosine": sims}))
        metrics[m]["cosine_median_noise50"] = float(np.median(sims))

        base = test[["id", "comment", "label_id", "label_name", "is_teencode", "replacements"]].copy()
        base["pred"], base["conf"], base["correct"] = pred, conf, correct
        base["pred_name"] = base["pred"].map(ec.LABEL_NAMES)
        for method, fn in [("t-SNE", run_tsne), ("UMAP", run_umap)]:
            print(f"[{m}] chạy {method}...")
            xy = fn(x, args.seed)
            if xy is None:
                continue
            d = base.copy()
            d["model"], d["method"], d["x"], d["y"] = m, method, xy[:, 0], xy[:, 1]
            coords.append(d)
        del model
        if device == "cuda":
            torch.cuda.empty_cache()

    coords = pd.concat(coords, ignore_index=True)
    stab = pd.concat(stab, ignore_index=True)
    coords.to_csv(os.path.join(OUT, "toa_do_2d.csv"), index=False, encoding="utf-8-sig")
    stab.to_csv(os.path.join(OUT, "on_dinh_bieu_dien.csv"), index=False, encoding="utf-8-sig")
    with open(os.path.join(OUT, "chi_so.json"), "w", encoding="utf-8") as f:
        json.dump({"seed": args.seed, **metrics}, f, ensure_ascii=False, indent=2)

    print("\nVẽ biểu đồ...")
    save(fig_by_label(coords, "t-SNE", metrics), "16_tsne_theo_nhan")
    if (coords["method"] == "UMAP").any():
        save(fig_by_label(coords, "UMAP", metrics), "17_umap_theo_nhan")
    save(fig_teencode(coords, "t-SNE", metrics), "18_tsne_cau_teencode")
    save(fig_stability(stab), "19_on_dinh_bieu_dien", width=1000)

    print("\nChỉ số (ghi vào báo cáo):")
    for m, v in metrics.items():
        print(f"  {m:9s} silhouette={v['silhouette']:.3f}  đúng={100 * v['accuracy']:.1f}%  "
              f"teencode đúng {v['teencode_correct']}/{v['teencode_n']}  "
              f"cosine trung vị khi nhiễu 50%={v['cosine_median_noise50']:.3f}")
    print(f"\nXong! Kết quả trong {OUT}")


if __name__ == "__main__":
    main()
