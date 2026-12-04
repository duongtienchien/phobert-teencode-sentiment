"""
Dashboard: Phân tích và trực quan hóa sắc thái bình luận tiếng Việt
(PhoBERT kết hợp module chuẩn hóa Teencode).

Chạy từ thư mục gốc của repo:
    pip install "streamlit>=1.50" plotly pandas scikit-learn pyvi
    streamlit run dashboard/app.py

Trang "Dự đoán trực tiếp" cần thêm torch + transformers và checkpoint đã fine-tune.
Dashboard tự động nhận diện thư mục checkpoints/ nếu đã tải về, hoặc có thể nhập
đường dẫn checkpoint ở thanh bên trái / biến môi trường PHOBERT_BASELINE, PHOBERT_PROPOSED.
"""
import ast
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "viz"))
import eda_charts as ec  # noqa: E402

DATA = os.path.join(ROOT, "data", "v2")
VIZ = os.path.join(ROOT, "viz", "outputs")
PRED = os.path.join(ROOT, "model_outputs")
EVAL = os.path.join(ROOT, "evaluation")
CKPT_DIR = os.path.join(ROOT, "checkpoints")

LABELS = [ec.LABEL_NAMES[i] for i in range(3)]
MODEL_COLORS = {"Baseline": ec.VERSION_COLORS["Gốc"], "Đề xuất": ec.VERSION_COLORS["Chuẩn hóa"]}
LABEL_BADGE_COLORS = {
    0: ("#fee2e2", "#b91c1c", "Tiêu cực"),
    1: ("#f1f5f9", "#334155", "Trung tính"),
    2: ("#dbeafe", "#1d4ed8", "Tích cực"),
}
DATASETS = {
    "test": "Test gốc",
    "noise_10": "Nhiễu 10%",
    "noise_30": "Nhiễu 30%",
    "noise_50": "Nhiễu 50%",
    "khong_dau": "Không dấu",
    "teencode": "Teencode thật",
}
SEEDS = [42, 123, 456]

ERROR_CAT_LABELS = {
    "nhap_nhang_trung_tinh": "Nhập nhằng Trung tính",
    "cau_hoi_phan_van": "Câu hỏi / phân vân",
    "phu_dinh_dao_chieu": "Phủ định đảo chiều",
    "mia_mai_sarcasm": "Mỉa mai / sarcasm",
    "ngu_canh_thieu": "Ngữ cảnh thiếu",
    "tieng_anh_slang": "Tiếng Anh / slang",
    "teencode_phuc_tap": "Teencode phức tạp",
    "phu_dinh_kep": "Phủ định kép",
    "other": "Khác (other)",
}

st.set_page_config(
    page_title="PhoBERT Teencode Sentiment · Dashboard",
    page_icon="💬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ----------------------------------------------------------------------------
# Custom CSS — Giao diện hiện đại, sạch sẽ, dễ đọc khi thuyết trình
# ----------------------------------------------------------------------------
st.markdown("""
<style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2.5rem;
        max-width: 1280px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
        color: #ffffff;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.25rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.12);
    }
    .hero-banner h1 {
        margin: 0 0 0.35rem 0;
        font-size: 1.65rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-banner p {
        margin: 0;
        font-size: 0.95rem;
        color: #dbeafe;
    }
    div[data-testid="stMetric"] {
        background: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 0.85rem 1rem;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
    .insight-box {
        background: #f8fafc;
        border-left: 4px solid #2563eb;
        border-radius: 0 10px 10px 0;
        padding: 0.85rem 1.1rem;
        margin: 0.5rem 0 1.1rem 0;
        font-size: 0.93rem;
        line-height: 1.55;
        color: #1e293b;
    }
    .insight-box b {
        color: #0f172a;
    }
    .sentiment-card {
        border: 1px solid #e2e8f0;
        border-radius: 12px;
        padding: 1rem 1.2rem;
        background: #ffffff;
        box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
    }
    .sentiment-badge {
        display: inline-block;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.95rem;
        margin-bottom: 0.35rem;
    }
</style>
""", unsafe_allow_html=True)


def insight(text: str):
    """Hiển thị hộp nhận xét chuẩn hóa dưới mỗi biểu đồ."""
    st.markdown(f'<div class="insight-box">💡 <b>Nhận xét:</b> {text}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------
# Tiện ích
# ----------------------------------------------------------------------------
@st.cache_resource
def plotly_js():
    from plotly.offline import get_plotlyjs
    return get_plotlyjs()


def show_html(path, height=520):
    """Nhúng một biểu đồ Plotly đã xuất ra HTML (thư mục viz/outputs).
    Thay thư viện plotly.js tải từ CDN bằng bản có sẵn trong máy -> chạy được cả khi không có mạng."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            html = f.read()
        html = re.sub(
            r'<script[^>]*src="https://cdn\.plot\.ly/[^"]*"[^>]*></script>',
            lambda _: f"<script>{plotly_js()}</script>",
            html,
            count=1,
        )
        components.html(html, height=height, scrolling=False)
    else:
        st.info(f"Chưa có biểu đồ `{os.path.relpath(path, ROOT)}`. Chạy script trong thư mục viz/ để tạo.")


def styled(fig, title, subtitle=None, height=420):
    return ec.style(fig, title, subtitle, height=height)


@st.cache_data
def load_splits():
    return ec.load_splits(DATA)


@st.cache_data
def load_metrics():
    p = os.path.join(EVAL, "01_metrics", "all_seeds_metrics_detailed.csv")
    if not os.path.exists(p):
        return None
    df = pd.read_csv(p)
    df["model"] = df["model"].replace({"Proposed": "Đề xuất"})
    return df


@st.cache_data
def load_error_detail():
    p = os.path.join(EVAL, "02_error_analysis", "error_detail_all.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data
def load_error_summary():
    p = os.path.join(EVAL, "02_error_analysis", "error_summary.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_data
def load_predictions(model, seed, dataset):
    name = "baseline" if model == "Baseline" else "proposed"
    p = os.path.join(PRED, f"{name}_model_seed{seed}_{dataset}_predictions.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


@st.cache_resource
def load_normalizer():
    from teencode_normalizer import TeencodeNormalizer
    train = pd.read_csv(os.path.join(DATA, "train.csv"))
    return TeencodeNormalizer(os.path.join(ROOT, "teencode_dict.json"), lexicon_texts=train["comment"].tolist())


def segment(text):
    try:
        from pyvi import ViTokenizer
        return ViTokenizer.tokenize(text)
    except ImportError:
        return text


def find_default_checkpoint(model_prefix: str) -> str:
    """Tự động dò checkpoint trong checkpoints/ hoặc thư mục gốc."""
    candidates = [
        os.path.join(CKPT_DIR, f"{model_prefix}_model_seed42"),
        os.path.join(CKPT_DIR, model_prefix),
        os.path.join(ROOT, f"{model_prefix}_model_seed42"),
    ]
    for c in candidates:
        if os.path.exists(os.path.join(c, "config.json")):
            return c
    return ""


@st.cache_resource
def load_model(path):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(path).to(device).eval()
    return tok, model, device


def predict(path, text):
    import torch
    tok, model, device = load_model(path)
    enc = tok([text], truncation=True, max_length=128, return_tensors="pt").to(device)
    with torch.no_grad():
        prob = torch.softmax(model(**enc).logits.float(), dim=-1)[0].cpu().numpy()
    return prob


def parse_list(x):
    try:
        return ast.literal_eval(x) if isinstance(x, str) else []
    except (ValueError, SyntaxError):
        return []


# ----------------------------------------------------------------------------
# Trang 1: Khám phá dữ liệu
# ----------------------------------------------------------------------------
def page_data():
    st.markdown("""
    <div class="hero-banner">
        <h1>📊 Khám phá dữ liệu bình luận tiếng Việt (v2)</h1>
        <p>Tổng quan dữ liệu sau làm sạch, phân bố nhãn mất cân bằng và phát hiện "đường tắt không dấu".</p>
    </div>
    """, unsafe_allow_html=True)

    df = load_splits()
    summary_p = os.path.join(VIZ, "eda", "summary.json")
    summary = json.load(open(summary_p, encoding="utf-8")) if os.path.exists(summary_p) else {}

    c = st.columns(4)
    c[0].metric("Số bình luận (sau làm sạch)", f"{len(df):,}".replace(",", "."), "4.896 → 4.478 câu")
    c[1].metric("Tập test", f"{(df['split'] == 'Test').sum()} câu",
                help="Train / Validation / Test = " + " / ".join(str((df["split"] == s).sum()) for s in ec.SPLIT_ORDER))
    c[2].metric("Câu có teencode", f"{100 * df['is_teencode'].mean():.1f}%", "621 câu chứa teencode")
    c[3].metric("Lớp Trung tính (ít nhất)", f"{100 * (df['label_id'] == 1).mean():.1f}%", "Tiêu cực chiếm 52%")

    tab = st.tabs(["Phân bố nhãn", "Độ dài câu", "Kiểu viết", "Nhóm nội dung", "Từ khóa", "Xem dữ liệu"])
    with tab[0]:
        show_html(os.path.join(VIZ, "eda", "01_phan_bo_nhan_theo_tap.html"), height=380)
        insight("Nhãn bị mất cân bằng (Tiêu cực chiếm ~52%, Trung tính chỉ ~21%). Vì vậy, nhóm chọn <b>Macro F1</b> làm thước đo chính thay vì Accuracy, đồng thời chia tập phân tầng (stratified 80/10/10) để cả 3 tập giữ nguyên tỷ lệ nhãn.")
    with tab[1]:
        show_html(os.path.join(VIZ, "eda", "02_do_dai_theo_nhan.html"))
        insight("Đa số bình luận mạng xã hội rất ngắn (trung bình chỉ vài chục từ), nên việc hiểu sai dù chỉ 1 từ teencode (như 'ko', 'thik') có thể làm đảo ngược hoàn toàn sắc thái cả câu.")
    with tab[2]:
        show_html(os.path.join(VIZ, "eda", "05_kieu_viet_theo_nhan.html"))
        insight("<b>Phát hiện quan trọng nhất từ EDA:</b> 22,6% câu Tiêu cực viết không dấu, trong khi Tích cực chỉ có 0,7%. Nếu không xử lý, mô hình sẽ học đường tắt sai ('không dấu = Tiêu cực'). Nhóm đã tăng cường bản bỏ dấu cho 2 lớp còn lại và tách riêng tập <code>test_khong_dau</code>.")
        show_html(os.path.join(VIZ, "eda", "03_ty_le_teencode_theo_nhan.html"), height=480)
        insight("Tỷ lệ teencode xuất hiện ở cả 3 lớp cảm xúc, chứng tỏ bài toán chuẩn hóa teencode ảnh hưởng đồng đều tới toàn bộ hệ thống phân loại chứ không chỉ riêng một nhãn nào.")
    with tab[3]:
        show_html(os.path.join(VIZ, "eda", "04_nhom_noi_dung_theo_nhan.html"), height=560)
        insight("Các nhóm nội dung mang tính chỉ trích, thất vọng hoặc châm biếm chiếm tỷ lệ cao ở lớp Tiêu cực; trong khi câu hỏi hoặc nhận xét trung lập thường rơi vào lớp Trung tính.")
    with tab[4]:
        wc = os.path.join(VIZ, "eda", "08_wordcloud_truoc_sau.png")
        if os.path.exists(wc):
            st.image(wc, caption="Từ nổi bật theo nhãn, trước và sau chuẩn hóa", use_container_width=True)
            insight("Sau khi chuẩn hóa, các biến thể teencode (như <code>ko</code>, <code>k</code>, <code>hok</code>) được gom về cùng một từ gốc chuẩn (<code>không</code>), giúp tần suất từ khóa sắc thái tập trung và rõ nghĩa hơn.")
        show_html(os.path.join(VIZ, "eda", "07_tu_tang_giam_sau_chuan_hoa.html"), height=560)
        insight("Các từ chuẩn như <i>không, biết, facebook, được, thích</i> tăng tần suất rõ rệt sau khi gộp hàng loạt biến thể teencode về dạng chuẩn.")
    with tab[5]:
        c1, c2, c3 = st.columns([1, 1, 2])
        split = c1.selectbox("Tập", ["Tất cả"] + ec.SPLIT_ORDER)
        label = c2.selectbox("Nhãn", ["Tất cả"] + LABELS)
        q = c3.text_input("Tìm trong bình luận", placeholder="vd: ko, quá, ngon...")
        d = df if split == "Tất cả" else df[df["split"] == split]
        d = d if label == "Tất cả" else d[d["label_name"] == label]
        if q:
            d = d[d["comment"].str.contains(q, case=False, na=False, regex=False)]
        only_tc = st.checkbox("Chỉ câu có teencode")
        if only_tc:
            d = d[d["is_teencode"]]
        st.caption(f"Tìm thấy {len(d)} câu phù hợp")
        st.dataframe(
            d[["comment", "label_name", "split", "normalized_text"]].rename(columns={
                "comment": "Bình luận gốc",
                "label_name": "Nhãn",
                "split": "Tập",
                "normalized_text": "Sau chuẩn hóa",
            }),
            width="stretch",
            height=420,
            hide_index=True,
        )
    if summary:
        with st.expander("Số liệu tổng quan (summary.json)"):
            st.json(summary)


# ----------------------------------------------------------------------------
# Trang 2: Chuẩn hóa teencode
# ----------------------------------------------------------------------------
def page_normalize():
    st.markdown("""
    <div class="hero-banner">
        <h1>🛠️ Module chuẩn hóa Teencode</h1>
        <p>Đưa 75 dạng teencode, viết tắt, ký tự kéo dài và emoji về tiếng Việt chuẩn trước khi tách từ.</p>
    </div>
    """, unsafe_allow_html=True)

    st.write("Chọn nhanh ví dụ mẫu hoặc tự gõ một bình luận để kiểm tra module (không cần GPU):")
    presets = {
        "Teencode nặng": "phim nay hay wá trời lun ko bít nói j luôn 😂😂",
        "Kéo dài chữ + viết tắt": "sp ngonnn quáaaa, giao hang nhanh dc 50k lun ak",
        "Phủ định teencode": "mk thay cai nay hok hay lam, hoi chan",
        "Tiếng Việt chuẩn": "Nội dung video rất ý nghĩa và bổ ích",
    }
    if "norm_input" not in st.session_state:
        st.session_state["norm_input"] = presets["Teencode nặng"]

    btn_cols = st.columns(len(presets))
    for col, (lbl, sample) in zip(btn_cols, presets.items()):
        if col.button(lbl, use_container_width=True):
            st.session_state["norm_input"] = sample

    text = st.text_input("Bình luận cần chuẩn hóa", key="norm_input")
    if text:
        norm, reps = load_normalizer().normalize(text)
        c1, c2 = st.columns(2)
        c1.markdown("**Trước chuẩn hóa**")
        c1.code(text, language=None)
        c2.markdown("**Sau chuẩn hóa**")
        c2.code(norm, language=None)
        if reps:
            st.markdown("**Các thay thế đã thực hiện:** " + " · ".join(f"`{a}` → `{b}`" for a, b in reps))
        else:
            st.markdown("Không có teencode nào cần thay thế.")

    tab = st.tabs(["Teencode phổ biến", "Độ phân mảnh từ vựng", "Tăng cường dữ liệu", "v1 và v2"])
    with tab[0]:
        show_html(os.path.join(VIZ, "eda", "06_top_teencode.html"), height=600)
        insight("Tổng cộng <b>765 lượt thay thế</b> thuộc <b>75 dạng teencode</b> trên toàn bộ tập dữ liệu (tác động 16,95% số câu). Dẫn đầu là các từ phổ biến như <code>biet → biết</code>, <code>fb → facebook</code>, <code>post → đăng</code>, <code>ko → không</code>.")
    with tab[1]:
        show_html(os.path.join(VIZ, "fragmentation", "10_phan_manh_tong_quan.html"))
        insight("Trên các câu chứa teencode, tỷ lệ từ bị tokenizer của PhoBERT xé thành nhiều subword vô nghĩa giảm mạnh từ <b>20,09% xuống 12,42%</b> (giảm <b>38,2%</b>), đồng thời số subword trung bình mỗi từ giảm từ 1,232 xuống 1,142.")
        show_html(os.path.join(VIZ, "fragmentation", "11_teencode_bi_tach.html"), height=600)
        insight("Những từ teencode ngắn hoặc sai chính tả vốn bị BPE tách vụn thành các ký tự đơn lẻ nay được khôi phục thành từ nguyên vẹn trong từ điển PhoBERT.")
        show_html(os.path.join(VIZ, "fragmentation", "12_phan_manh_tung_cau.html"), height=400)
        insight("Biểu đồ từng câu minh họa trực quan số mảnh subword giảm rõ rệt sau khi đi qua module chuẩn hóa.")
    with tab[2]:
        show_html(os.path.join(VIZ, "teencode_before_after", "15_teencode_truoc_sau.html"))
        insight("Tất cả các dạng teencode, ký tự kéo dài, emoji cảm xúc và đơn vị tiền tệ đều được chuẩn hóa nhất quán mà vẫn giữ nguyên cấu trúc ngữ nghĩa gốc của câu.")
        show_html(os.path.join(VIZ, "compare", "13_so_sanh_do_nhieu.html"))
        insight("So với bộ chuẩn UIT-VSMEC, bộ dữ liệu nhóm chọn chứa nhiều teencode (10,2% vs 6,6%) và câu không dấu (13,9% vs 0,1%) hơn — sát với thực tế bình luận mạng xã hội hơn.")
    with tab[3]:
        show_html(os.path.join(VIZ, "eda", "09_teencode_bi_sot.html"), height=560)
        insight("So sánh v1 và v2 cho thấy các lỗi dính dấu câu, từ ghép teencode và teencode ẩn trong dữ liệu đã được rà soát và bổ sung vào bộ test v2 sạch hơn (448 câu test + 56 câu teencode thật).")


# ----------------------------------------------------------------------------
# Trang 3: Kết quả mô hình
# ----------------------------------------------------------------------------
def fig_f1_by_set(m, metric, label):
    g = m.groupby(["model", "dataset"])[metric].agg(["mean", "std"]).reset_index()
    fig = go.Figure()
    for model, color in MODEL_COLORS.items():
        s = g[g["model"] == model].set_index("dataset").reindex(list(DATASETS))
        fig.add_bar(
            x=list(DATASETS.values()),
            y=100 * s["mean"],
            name=model,
            marker=dict(color=color, cornerradius=4),
            error_y=dict(type="data", array=100 * s["std"], color=ec.INK_2, thickness=1.5),
            text=[f"{100 * v:.1f}" for v in s["mean"]],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{x} · " + model + ": %{y:.2f}%<extra></extra>",
        )
    fig.update_yaxes(title=f"{label} (%)", range=[50, 100])
    fig.update_layout(barmode="group")
    return styled(
        fig,
        f"{label} của hai mô hình trên 6 tập kiểm tra",
        f"Trung bình ± độ lệch chuẩn qua {m['seed'].nunique()} seed ({', '.join(map(str, sorted(m['seed'].unique())))})",
        height=440,
    )


def fig_noise_curve(m, metric, label):
    sets = ["test", "noise_10", "noise_30", "noise_50"]
    xs = [0, 10, 30, 50]
    g = m[m["dataset"].isin(sets)].groupby(["model", "dataset"])[metric].agg(["mean", "std"])
    fig = go.Figure()
    for model, color in MODEL_COLORS.items():
        s = g.loc[model].reindex(sets)
        fig.add_scatter(
            x=xs,
            y=100 * s["mean"],
            name=model,
            mode="lines+markers",
            line=dict(color=color, width=3),
            marker=dict(size=9),
            error_y=dict(type="data", array=100 * s["std"], color=color, thickness=1.5),
            hovertemplate=model + " · nhiễu %{x}%: %{y:.2f}%<extra></extra>",
        )
    fig.update_xaxes(title="Mức chèn teencode (%)", tickvals=xs)
    fig.update_yaxes(title=f"{label} (%)")
    return styled(
        fig,
        "Khi teencode càng nhiều, khoảng cách giữa hai mô hình càng lớn",
        "Trung bình ± độ lệch chuẩn qua các seed",
        height=420,
    )


def fig_confusion(df, model):
    from sklearn.metrics import confusion_matrix, f1_score
    y, p = df["true_label"], df["predicted_label"]
    cm = confusion_matrix(y, p, labels=[0, 1, 2])
    pct = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    color = MODEL_COLORS[model]
    fig = go.Figure(go.Heatmap(
        z=pct,
        x=LABELS,
        y=LABELS,
        colorscale=[[0, "#ffffff"], [1, color]],
        zmin=0,
        zmax=1,
        showscale=False,
        text=[[f"{cm[i, j]}<br>({100 * pct[i, j]:.0f}%)" for j in range(3)] for i in range(3)],
        texttemplate="%{text}",
        textfont=dict(size=14),
        hovertemplate="Thật: %{y}<br>Dự đoán: %{x}<br>%{text}<extra></extra>",
    ))
    fig.update_xaxes(title="Nhãn dự đoán", side="bottom")
    fig.update_yaxes(title="Nhãn thật", autorange="reversed")
    acc = (y == p).mean()
    f1 = f1_score(y, p, average="macro", zero_division=0)
    return styled(fig, model, f"Accuracy {100 * acc:.1f}% · Macro F1 {100 * f1:.1f}%", height=400)


def page_results():
    st.markdown("""
    <div class="hero-banner">
        <h1>📈 Kết quả đánh giá mô hình (3 Seed: 42, 123, 456)</h1>
        <p>Đối chứng toàn diện giữa Baseline và Mô hình Đề xuất trên 6 tập kiểm thử và phân tích sai số.</p>
    </div>
    """, unsafe_allow_html=True)

    m = load_metrics()
    if m is None:
        st.warning("Chưa có evaluation/01_metrics/all_seeds_metrics_detailed.csv.")
        return
    metric_name = st.radio("Chỉ số đánh giá", ["Macro F1", "Accuracy"], horizontal=True)
    metric = {"Macro F1": "macro_f1", "Accuracy": "accuracy"}[metric_name]

    g = m.groupby(["model", "dataset"])[metric].mean().unstack(0)
    cols = st.columns(3)
    for col, ds in zip(cols, ["test", "noise_50", "teencode"]):
        b, p = g.loc[ds, "Baseline"], g.loc[ds, "Đề xuất"]
        col.metric(f"{DATASETS[ds]} · Đề xuất", f"{100 * p:.2f}%", f"{100 * (p - b):+.2f} điểm so với Baseline")

    tab = st.tabs([
        "So sánh 6 tập",
        "Theo mức nhiễu",
        "Ma trận nhầm lẫn",
        "F1 từng lớp",
        "Không gian biểu diễn (t-SNE)",
        "Câu hai mô hình đoán khác nhau",
        "Phân tích lỗi (Error Analysis)",
    ])
    with tab[0]:
        st.plotly_chart(fig_f1_by_set(m, metric, metric_name), width="stretch")
        insight("Mô hình <b>Đề xuất vượt Baseline trên cả 6 tập kiểm thử</b>. Mức tăng rõ rệt nhất xuất hiện ở tập <b>Teencode thật (+2,48 điểm Macro F1)</b> và <b>Nhiễu 50% (+1,32 điểm)</b>. Riêng tập <i>Không dấu</i> cả hai mô hình đều giảm xuống ~66–67% do thiếu bước khôi phục dấu thanh.")
    with tab[1]:
        st.plotly_chart(fig_noise_curve(m, metric, metric_name), width="stretch")
        insight("Khi mức nhiễu tăng từ 0% lên 50%, Macro F1 của Baseline tụt <b>2,07 điểm</b> (85,08% → 83,01%), trong khi mô hình Đề xuất chỉ giảm <b>1,13 điểm</b> (85,46% → 84,33%) và có độ lệch chuẩn ổn định hơn.")
    with tab[2]:
        c1, c2 = st.columns(2)
        ds = c1.selectbox("Tập kiểm tra", list(DATASETS), format_func=DATASETS.get)
        seed = c2.selectbox("Seed", SEEDS)
        cols = st.columns(2)
        for col, model in zip(cols, MODEL_COLORS):
            d = load_predictions(model, seed, ds)
            if d is None:
                col.info(f"Thiếu file dự đoán của {model}, seed {seed}, tập {ds}.")
            else:
                col.plotly_chart(fig_confusion(d, model), width="stretch")
        insight("Nhầm lẫn chủ yếu xảy ra ở ranh giới giữa lớp <b>Trung tính</b> với <b>Tiêu cực/Tích cực</b>. Trên các tập có teencode hoặc nhiễu cao, mô hình Đề xuất nhận diện chính xác lớp Trung tính và Tiêu cực tốt hơn rõ rệt.")
    with tab[3]:
        per = m.groupby(["model", "dataset"])[["f1_neg", "f1_neu", "f1_pos"]].mean().reset_index()
        ds = st.selectbox("Tập", list(DATASETS), format_func=DATASETS.get, key="perclass")
        fig = go.Figure()
        for model, color in MODEL_COLORS.items():
            r = per[(per["model"] == model) & (per["dataset"] == ds)].iloc[0]
            vals = [r["f1_neg"], r["f1_neu"], r["f1_pos"]]
            fig.add_bar(
                x=LABELS,
                y=[100 * v for v in vals],
                name=model,
                marker=dict(color=color, cornerradius=4),
                text=[f"{100 * v:.1f}" for v in vals],
                textposition="outside",
                cliponaxis=False,
            )
        fig.update_yaxes(title="F1 (%)", range=[0, 105])
        fig.update_layout(barmode="group")
        st.plotly_chart(styled(fig, f"F1 từng lớp · {DATASETS[ds]}", "Trung bình qua các seed"), width="stretch")
        insight("<b>Lớp Trung tính</b> (ít mẫu nhất — 21%) hưởng lợi nhiều nhất từ chuẩn hóa teencode: F1 tăng đều trên cả 6 tập (từ +1,2 điểm ở nhiễu 50% đến +8,2 điểm ở teencode thật).")
    with tab[4]:
        tsne_dir = os.path.join(VIZ, "tsne_umap")
        if not os.path.exists(os.path.join(tsne_dir, "16_tsne_theo_nhan.html")):
            st.info("Chưa có kết quả t-SNE. Chạy `python viz/tsne_umap.py --ckpt-dir <thư mục checkpoint>` trên Colab.")
        else:
            which = st.radio(
                "Biểu đồ",
                ["t-SNE theo nhãn", "UMAP theo nhãn", "Câu có teencode", "Độ ổn định khi có nhiễu"],
                horizontal=True,
            )
            name = {
                "t-SNE theo nhãn": "16_tsne_theo_nhan",
                "UMAP theo nhãn": "17_umap_theo_nhan",
                "Câu có teencode": "18_tsne_cau_teencode",
                "Độ ổn định khi có nhiễu": "19_on_dinh_bieu_dien",
            }[which]
            show_html(os.path.join(tsne_dir, f"{name}.html"), height=600 if name != "19_on_dinh_bieu_dien" else 420)
            tsne_insights = {
                "t-SNE theo nhãn": "Ba cụm cảm xúc tách biệt rõ ràng trong không gian biểu diễn của mô hình Đề xuất.",
                "UMAP theo nhãn": "UMAP giữ cấu trúc toàn cục và xác nhận ranh giới phân tách 3 lớp sắc thái rõ nét.",
                "Câu có teencode": "Baseline có xu hướng tách các câu teencode thành cụm riêng theo cách viết (đúng 51/56), còn Đề xuất đưa các câu teencode hòa vào đúng cụm câu chuẩn cùng nhãn (đúng 53/56).",
                "Độ ổn định khi có nhiễu": "Trên 294 câu bị biến đổi ở nhiễu 50%, có tới <b>69,7% số câu ở mô hình Đề xuất giữ nguyên vector biểu diễn</b> (cosine ≥ 0,999), so với chỉ <b>0,7%</b> ở Baseline.",
            }
            insight(tsne_insights[which])
            cs = os.path.join(tsne_dir, "chi_so.json")
            if os.path.exists(cs):
                with st.expander("Chi tiết chỉ số không gian biểu diễn (chi_so.json)"):
                    st.json(json.load(open(cs, encoding="utf-8")), expanded=False)
    with tab[5]:
        c1, c2 = st.columns(2)
        ds = c1.selectbox("Tập", list(DATASETS), format_func=DATASETS.get, key="diff")
        seed = c2.selectbox("Seed", SEEDS, key="diffseed")
        b, p = load_predictions("Baseline", seed, ds), load_predictions("Đề xuất", seed, ds)
        if b is None or p is None:
            st.info("Thiếu file dự đoán.")
        else:
            d = b[["id", "comment", "true_label", "predicted_label"]].merge(
                p[["id", "predicted_label", "replacements"]], on="id", suffixes=("_b", "_p")
            )
            d = d[d["predicted_label_b"] != d["predicted_label_p"]].copy()
            d["Kết quả"] = np.where(
                d["predicted_label_p"] == d["true_label"],
                "Chỉ Đề xuất đúng",
                np.where(d["predicted_label_b"] == d["true_label"], "Chỉ Baseline đúng", "Cả hai sai"),
            )
            d["Module thay đổi"] = d["replacements"].map(lambda x: ", ".join(parse_list(x)) or "—")
            for c in ["true_label", "predicted_label_b", "predicted_label_p"]:
                d[c] = d[c].map(ec.LABEL_NAMES)
            counts = d["Kết quả"].value_counts()
            st.caption(" · ".join(f"{k}: {v}" for k, v in counts.items()))
            st.dataframe(
                d.rename(columns={
                    "comment": "Bình luận",
                    "true_label": "Nhãn thật",
                    "predicted_label_b": "Baseline",
                    "predicted_label_p": "Đề xuất",
                })[["Bình luận", "Module thay đổi", "Nhãn thật", "Baseline", "Đề xuất", "Kết quả"]],
                width="stretch",
                hide_index=True,
                height=420,
            )
            insight("Bảng đối chiếu trực tiếp những câu mà 2 mô hình đưa ra dự đoán khác nhau — cho thấy các ca có teencode được module khôi phục giúp Đề xuất sửa sai cho Baseline.")
    with tab[6]:
        err_df = load_error_detail()
        err_sum = load_error_summary()
        if err_df is None:
            st.info("Chưa có dữ liệu phân tích lỗi. Chạy `python evaluation/02_error_analysis/error_analysis.py`.")
        else:
            if err_sum is not None:
                c1, c2 = st.columns(2)
                for col, model in zip([c1, c2], ["Baseline", "Proposed"]):
                    sub = err_sum[err_sum["model"] == model]
                    if not sub.empty:
                        model_vi = "Baseline" if model == "Baseline" else "Đề xuất"
                        tc_row = sub[sub["test_set"] == "teencode"]
                        if not tc_row.empty:
                            r = tc_row.iloc[0]
                            col.metric(f"Tỷ lệ lỗi Teencode thật · {model_vi}", f"{r['error_rate_%']}%", f"{int(r['n_errors'])}/{int(r['n_total'])} câu sai", delta_color="inverse")

            cat_counts = {}
            for cats in err_df["error_category"].dropna():
                for c in str(cats).split("|"):
                    lbl = ERROR_CAT_LABELS.get(c, c)
                    cat_counts[lbl] = cat_counts.get(lbl, 0) + 1
            df_cat = pd.DataFrame(list(cat_counts.items()), columns=["Nhóm lỗi", "Số lượng"]).sort_values("Số lượng", ascending=True)
            fig_err = go.Figure(go.Bar(
                y=df_cat["Nhóm lỗi"],
                x=df_cat["Số lượng"],
                orientation="h",
                marker=dict(color="#6366f1", cornerradius=4),
                text=df_cat["Số lượng"],
                textposition="outside",
            ))
            fig_err.update_xaxes(title="Số lượng câu lỗi")
            st.plotly_chart(styled(fig_err, "Phân bố nguyên nhân lỗi (Seed 42, tập Test + Teencode)", "Nhóm 'other' đã được bóc tách chi tiết theo đặc trưng ngữ nghĩa", height=420), width="stretch")
            insight("Phần lớn lỗi còn lại không phải do sót teencode (<code>n_teencode_missed = 0</code>), mà tập trung ở các ca khó về ngữ nghĩa như <b>nhập nhằng Trung tính</b>, <b>câu hỏi tu từ</b>, <b>phủ định đảo chiều</b> và <b>mỉa mai / sarcasm</b>.")

            sel_model = st.selectbox("Lọc theo mô hình", ["Tất cả", "Baseline", "Proposed"], key="err_model")
            view_err = err_df if sel_model == "Tất cả" else err_df[err_df["model"] == sel_model]
            st.dataframe(
                view_err[["model", "test_set", "comment", "true_name", "pred_name", "error_category", "confidence"]].rename(columns={
                    "model": "Mô hình", "test_set": "Tập", "comment": "Bình luận",
                    "true_name": "Nhãn thật", "pred_name": "Dự đoán",
                    "error_category": "Nhóm lỗi", "confidence": "Độ tin cậy",
                }),
                width="stretch",
                hide_index=True,
                height=340,
            )


# ----------------------------------------------------------------------------
# Trang 4: Dự đoán trực tiếp
# ----------------------------------------------------------------------------
def page_predict(paths):
    st.markdown("""
    <div class="hero-banner">
        <h1>🔮 Dự đoán sắc thái bình luận trực tiếp</h1>
        <p>Trải nghiệm trọn vẹn pipeline: Bình luận thô → Chuẩn hóa Teencode → Tách từ PyVi → PhoBERT.</p>
    </div>
    """, unsafe_allow_html=True)

    presets = {
        "Teencode tích cực": "sp nay xài ok phết, giao hàng nhanh wá 👍",
        "Teencode tiêu cực": "ko thik cai nay chut nao het, chat luong te wa",
        "Mỉa mai / Sarcasm": "quán cơm quê giá cổng trời thế này 🥺",
        "Không dấu": "phim nay xem chan qua di mat",
        "Trung tính": "binh thuong thoi, khong co gi dac biet",
    }
    if "pred_input" not in st.session_state:
        st.session_state["pred_input"] = presets["Teencode tích cực"]

    bcols = st.columns(len(presets))
    for col, (lbl, sample) in zip(bcols, presets.items()):
        if col.button(lbl, use_container_width=True, key=f"pbtn_{lbl}"):
            st.session_state["pred_input"] = sample

    text = st.text_area("Nhập một bình luận tiếng Việt", key="pred_input", height=90)
    if not text.strip():
        return
    norm, reps = load_normalizer().normalize(text)
    raw_seg, norm_seg = segment(text.lower()), segment(norm)

    st.subheader("1. Chuẩn hóa teencode")
    st.code(norm, language=None)
    st.caption("Thay thế: " + (" · ".join(f"`{a}` → `{b}`" for a, b in reps) if reps else "không có"))

    st.subheader("2. Tách từ (PyVi)")
    c1, c2 = st.columns(2)
    c1.caption("Đầu vào của Baseline")
    c1.code(raw_seg, language=None)
    c2.caption("Đầu vào của mô hình Đề xuất")
    c2.code(norm_seg, language=None)

    st.subheader("3. PhoBERT phân loại")
    ready = {m: p for m, p in paths.items() if p and os.path.exists(os.path.join(p, "config.json"))}
    if not ready:
        st.info("Chưa tìm thấy checkpoint. Đặt thư mục `baseline_model_seed42` và `proposed_model_seed42` vào `checkpoints/` hoặc dán đường dẫn ở thanh bên trái.")
        return
    try:
        probs = {m: predict(p, raw_seg if m == "Baseline" else norm_seg) for m, p in ready.items()}
    except ImportError:
        st.error("Cần cài thêm: `pip install torch transformers`")
        return

    cols = st.columns(len(probs))
    for col, (m, prob) in zip(cols, probs.items()):
        k = int(prob.argmax())
        bg, fg, lbl_vi = LABEL_BADGE_COLORS[k]
        with col:
            st.markdown(f"""
            <div class="sentiment-card">
                <div style="font-size:0.85rem;color:#64748b;margin-bottom:4px;">Mô hình <b>{m}</b></div>
                <span class="sentiment-badge" style="background:{bg};color:{fg};">{lbl_vi}</span>
                <div style="font-size:1.35rem;font-weight:700;color:#0f172a;">{100 * prob[k]:.1f}% <span style="font-size:0.85rem;font-weight:400;color:#64748b;">độ tin cậy</span></div>
            </div>
            """, unsafe_allow_html=True)

    fig = go.Figure()
    for m, prob in probs.items():
        fig.add_bar(
            y=LABELS,
            x=100 * prob,
            name=m,
            orientation="h",
            marker=dict(color=MODEL_COLORS[m], cornerradius=4),
            text=[f"{100 * v:.1f}%" for v in prob],
            textposition="outside",
            cliponaxis=False,
        )
    fig.update_xaxes(title="Xác suất (%)", range=[0, 112])
    fig.update_yaxes(autorange="reversed")
    fig.update_layout(barmode="group")
    st.plotly_chart(styled(fig, "Phân bố xác suất từng nhãn", height=320), width="stretch")
    insight("Khi câu chứa teencode, mô hình Đề xuất nhận được câu đã chuẩn hóa sạch sẽ nên phân bố xác suất tự tin và chính xác hơn Baseline.")


# ----------------------------------------------------------------------------
def main():
    st.sidebar.title("💬 Sắc thái bình luận")
    st.sidebar.caption("PhoBERT + module chuẩn hóa Teencode")
    page = st.sidebar.radio(
        "Điều hướng",
        ["Khám phá dữ liệu", "Chuẩn hóa teencode", "Kết quả mô hình", "Dự đoán trực tiếp"],
    )

    default_bl = os.environ.get("PHOBERT_BASELINE", "") or find_default_checkpoint("baseline")
    default_pr = os.environ.get("PHOBERT_PROPOSED", "") or find_default_checkpoint("proposed")

    with st.sidebar.expander("Checkpoint (cho trang Dự đoán)", expanded=(page == "Dự đoán trực tiếp")):
        paths = {
            "Baseline": st.text_input("Baseline", default_bl),
            "Đề xuất": st.text_input("Đề xuất", default_pr),
        }

    st.sidebar.markdown("---")
    st.sidebar.caption("Đồ án: Phân tích & trực quan hóa dữ liệu\nTrường Đại học Điện lực · 2026")

    {
        "Khám phá dữ liệu": page_data,
        "Chuẩn hóa teencode": page_normalize,
        "Kết quả mô hình": page_results,
    }.get(page, lambda: page_predict(paths))()


main()
