"""
Thí nghiệm XỬ LÝ MẤT CÂN BẰNG DỮ LIỆU bằng class weight (giả thuyết H5).

Giống hệt train_model_extended.py (cùng dữ liệu data/v2, cùng siêu tham số, 3 seed),
chỉ khác hàm mất mát: cross-entropy có trọng số w_c = N / (K * N_c), tính từ train_aug.
Lớp ít mẫu (Trung tính) được phạt nặng hơn khi đoán sai.

Chạy trên Colab (có GPU), từ thư mục gốc repo, khoảng 35-40 phút cho 6 lần train:
    !pip install -q transformers scikit-learn pandas
    !python train_class_weight.py

Chỉ chạy mô hình Đề xuất (nhanh gấp đôi):
    !python train_class_weight.py --models proposed

Kết quả (đẩy cả thư mục này lên GitHub):
    model_outputs/class_weight/<model>_cw_seed<S>_<tập>_predictions.csv
    model_outputs/class_weight/cw_metrics_all_seeds.csv     từng seed, từng tập
    model_outputs/class_weight/cw_vs_nocw_summary.csv       so sánh có/không class weight (trung bình 3 seed)
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import Dataset
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
                          Trainer, TrainingArguments, set_seed)

ap = argparse.ArgumentParser()
ap.add_argument("--models", default="baseline,proposed", help="baseline,proposed hoặc chỉ proposed")
ap.add_argument("--seeds", default="42,123,456")
ap.add_argument("--model-name", default="vinai/phobert-base")
ap.add_argument("--limit", type=int, default=0, help="chỉ dùng để chạy thử nhanh: lấy N câu train")
ap.add_argument("--epochs", type=int, default=3)
args_cli = ap.parse_args()

# Giữ nguyên cấu hình của train_model_extended.py
MAX_LENGTH, BATCH_SIZE, EPOCHS, LEARNING_RATE = 128, 8, args_cli.epochs, 2e-5
DATA_DIR = "data/v2"
OUT_DIR = "model_outputs/class_weight"
LABEL_NAMES = ["negative", "neutral", "positive"]
MODELS = {"baseline": ("Baseline", "text_raw_segmented"),
          "proposed": ("Proposed", "text_normalized_segmented")}
TEST_SETS = {"test": "test.csv", "teencode": "test_teencode.csv", "noise_10": "test_noise_10.csv",
             "noise_30": "test_noise_30.csv", "noise_50": "test_noise_50.csv", "khong_dau": "test_khong_dau.csv"}
os.makedirs(OUT_DIR, exist_ok=True)

train_df = pd.read_csv(f"{DATA_DIR}/train_aug.csv")
if args_cli.limit:
    train_df = train_df.sample(args_cli.limit, random_state=0)
val_df = pd.read_csv(f"{DATA_DIR}/val.csv")
tests = {k: pd.read_csv(f"{DATA_DIR}/{v}") for k, v in TEST_SETS.items()}

# ---- Trọng số lớp: w_c = N / (K * N_c) ----
counts = train_df["label_id"].value_counts().reindex([0, 1, 2]).values.astype(float)
class_weights = counts.sum() / (3 * counts)
print("Thiết bị:", "CUDA" if torch.cuda.is_available() else "CPU")
print("Số câu mỗi lớp (train_aug):", dict(zip(LABEL_NAMES, counts.astype(int))))
print("Class weight:", dict(zip(LABEL_NAMES, class_weights.round(3))))

tokenizer = AutoTokenizer.from_pretrained(args_cli.model_name)
collator = DataCollatorWithPadding(tokenizer=tokenizer)


class SentimentDataset(Dataset):
    def __init__(self, df, col):
        self.texts, self.labels = df[col].astype(str).tolist(), df["label_id"].astype(int).tolist()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        enc = tokenizer(self.texts[i], truncation=True, max_length=MAX_LENGTH)
        enc["labels"] = self.labels[i]
        return enc


class WeightedTrainer(Trainer):
    """Trainer dùng cross-entropy có trọng số lớp."""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        weight = torch.tensor(class_weights, dtype=torch.float, device=outputs.logits.device)
        loss = torch.nn.functional.cross_entropy(outputs.logits, labels, weight=weight)
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    pred = np.argmax(logits, axis=-1)
    return {"accuracy": accuracy_score(labels, pred),
            "macro_f1": f1_score(labels, pred, labels=[0, 1, 2], average="macro", zero_division=0)}


def evaluate(trainer, df, col, path):
    out = trainer.predict(SentimentDataset(df, col))
    prob = torch.softmax(torch.tensor(out.predictions), dim=-1).numpy()
    pred = prob.argmax(1)
    res = df.copy()
    res["true_label"], res["predicted_label"] = df["label_id"].astype(int), pred
    res["predicted_name"], res["confidence"] = [LABEL_NAMES[p] for p in pred], prob.max(1)
    res.to_csv(path, index=False, encoding="utf-8-sig")
    y = res["true_label"]
    f1c = f1_score(y, pred, labels=[0, 1, 2], average=None, zero_division=0)
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, labels=[0, 1, 2], average="macro", zero_division=0),
            "f1_neg": f1c[0], "f1_neu": f1c[1], "f1_pos": f1c[2]}


rows = []
for key in [m.strip() for m in args_cli.models.split(",")]:
    title, col = MODELS[key]
    for seed in [int(s) for s in args_cli.seeds.split(",")]:
        print(f"\n{'=' * 60}\n{title} + class weight · seed {seed}\n{'=' * 60}")
        set_seed(seed)
        model = AutoModelForSequenceClassification.from_pretrained(
            args_cli.model_name, num_labels=3, id2label=dict(enumerate(LABEL_NAMES)),
            label2id={n: i for i, n in enumerate(LABEL_NAMES)})
        run_dir = f"cw_runs/{key}_cw_seed{seed}"
        targs = TrainingArguments(
            output_dir=run_dir, num_train_epochs=EPOCHS, per_device_train_batch_size=BATCH_SIZE,
            per_device_eval_batch_size=BATCH_SIZE, learning_rate=LEARNING_RATE, weight_decay=0.01,
            eval_strategy="epoch", save_strategy="epoch", load_best_model_at_end=True,
            metric_for_best_model="eval_macro_f1", greater_is_better=True, save_total_limit=1,
            logging_steps=50, report_to="none", seed=seed, data_seed=seed, dataloader_num_workers=0)
        trainer = WeightedTrainer(model=model, args=targs, train_dataset=SentimentDataset(train_df, col),
                                  eval_dataset=SentimentDataset(val_df, col), processing_class=tokenizer,
                                  data_collator=collator, compute_metrics=compute_metrics)
        trainer.train()
        for name, df in tests.items():
            m = evaluate(trainer, df, col, f"{OUT_DIR}/{key}_cw_seed{seed}_{name}_predictions.csv")
            rows.append({"model": title, "seed": seed, "dataset": name, **m})
            print(f"  {name:10s} acc={m['accuracy']:.4f}  macro_f1={m['macro_f1']:.4f}  f1_trung_tinh={m['f1_neu']:.4f}")
        del model, trainer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

cw = pd.DataFrame(rows)
cw.to_csv(f"{OUT_DIR}/cw_metrics_all_seeds.csv", index=False, encoding="utf-8-sig")

# ---- So sánh với kết quả KHÔNG class weight đã có (evaluation/01_metrics) ----
ref_path = "evaluation/01_metrics/all_seeds_metrics_detailed.csv"
if os.path.exists(ref_path) and not args_cli.limit:
    ref = pd.read_csv(ref_path)
    cols = ["macro_f1", "f1_neu", "accuracy"]
    a = ref[ref["model"].isin(cw["model"].unique())].groupby(["model", "dataset"])[cols].agg(["mean", "std"])
    b = cw.groupby(["model", "dataset"])[cols].agg(["mean", "std"])
    a.columns = [f"{c}_{s}_khong_cw" for c, s in a.columns]
    b.columns = [f"{c}_{s}_co_cw" for c, s in b.columns]
    s = a.join(b, how="inner")
    for c in cols:
        s[f"{c}_chenh_lech"] = s[f"{c}_mean_co_cw"] - s[f"{c}_mean_khong_cw"]
    s = (100 * s).round(2).reset_index()
    s.to_csv(f"{OUT_DIR}/cw_vs_nocw_summary.csv", index=False, encoding="utf-8-sig")
    print("\nSO SÁNH CÓ / KHÔNG CLASS WEIGHT (điểm %, trung bình 3 seed):")
    print(s[["model", "dataset", "macro_f1_mean_khong_cw", "macro_f1_mean_co_cw", "macro_f1_chenh_lech",
             "f1_neu_mean_khong_cw", "f1_neu_mean_co_cw", "f1_neu_chenh_lech"]].to_string(index=False))
print(f"\nXong! Kết quả trong {OUT_DIR}/ — nhớ đẩy thư mục này lên GitHub (không cần đẩy cw_runs/).")
