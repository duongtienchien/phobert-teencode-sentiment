"""
evaluation/03_inference_pipeline/inference_pipeline.py
-------------------------------------------------------
Nhanh feat/evaluation (Ni 3 - Son)  —  CN 22/11

Inference pipeline:
  cau tho -> teencode_normalizer.py -> pyvi ViTokenizer -> PhoBERT -> nhan

Ghi chu:
  - Dung TeencodeNormalizer that tu teencode_normalizer.py cua du an
  - PhoBERT: can checkpoint tu Ni 2 (Up len Drive chung)
    -> Neu khong co checkpoint, Step 3 se bao "PENDING"
  - Chay thu nghiem: python inference_pipeline.py
"""

import os
import sys
import re
import json
import pandas as pd

# Project root
BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT  = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, BASE)
os.makedirs(OUT, exist_ok=True)

LABEL_MAP = {0: "Negative (Tieu cuc)", 1: "Neutral (Trung tinh)", 2: "Positive (Tich cuc)"}


# ===========================================================================
# STEP 1: Teencode Normalization — dung TeencodeNormalizer that cua du an
# ===========================================================================
def _load_normalizer():
    """
    Load TeencodeNormalizer tu teencode_normalizer.py.
    Tra ve normalizer object, hoac None neu import that bai.
    """
    try:
        from teencode_normalizer import TeencodeNormalizer
        tc_dict_path = os.path.join(BASE, "teencode_dict.json")
        if os.path.exists(tc_dict_path):
            norm = TeencodeNormalizer(tc_dict_path)
        else:
            # Thu khoi tao khong co dict file
            norm = TeencodeNormalizer()
        print(f"  [OK] TeencodeNormalizer loaded tu: {tc_dict_path}")
        return norm
    except ImportError as e:
        print(f"  [WARN] Khong import duoc TeencodeNormalizer: {e}")
        return None
    except Exception as e:
        print(f"  [WARN] Loi khi khoi tao TeencodeNormalizer: {e}")
        return None


# Singleton normalizer (load 1 lan)
_NORMALIZER = None


def step1_normalize(text: str) -> tuple:
    """
    Chuan hoa teencode qua TeencodeNormalizer that.
    Tra ve (normalized_text, replacements_list).
    """
    global _NORMALIZER
    if _NORMALIZER is None:
        _NORMALIZER = _load_normalizer()

    if _NORMALIZER is not None:
        try:
            normalized, replacements = _NORMALIZER.normalize(text)
            return normalized, replacements if isinstance(replacements, list) else []
        except Exception as e:
            print(f"  [WARN] normalize() loi: {e} — dung fallback")

    # Fallback: regex co ban
    replacements = []
    result = text.lower()
    BASIC_MAP = {
        r"\bko\b": "khong", r"\bk\b": "khong", r"\bkg\b": "khong",
        r"\bbt\b": "binh thuong", r"\bmk\b": "minh",
        r"\btui\b": "toi",  r"\bbn\b": "ban",
        r"\bdc\b": "duoc",  r"\bthik\b": "thich", r"\blm\b": "lam",
        r"\bvs\b": "voi",   r"\bhok\b": "khong",  r"\bpk\b": "phai khong",
    }
    for pat, repl in BASIC_MAP.items():
        m = re.search(pat, result, re.IGNORECASE)
        if m:
            original = m.group()
            result = re.sub(pat, repl, result, flags=re.IGNORECASE)
            replacements.append(f"{original}->{repl}")
    result = re.sub(r'(.)\1{2,}', r'\1\1', result)
    return result, replacements


# ===========================================================================
# STEP 2: Tach tu PyVi
# ===========================================================================
def step2_tokenize_pyvi(text: str) -> str:
    """Tach tu bang PyVi ViTokenizer."""
    try:
        from pyvi import ViTokenizer
        return ViTokenizer.tokenize(text)
    except ImportError:
        print("  [WARN] pyvi chua cai dat — giu nguyen text")
        return text
    except Exception as e:
        print(f"  [WARN] pyvi loi: {e}")
        return text


# ===========================================================================
# STEP 3: PhoBERT Inference
# ===========================================================================
def _load_phobert(checkpoint_path: str = None):
    """
    Load PhoBERT model tu checkpoint cua Ni 2.
    checkpoint_path: duong dan den thu muc checkpoint.
    Tra ve (model, tokenizer) hoac (None, None).
    """
    if checkpoint_path is None:
        # Thu tim tu bien moi truong hoac thu muc checkpoints/
        checkpoint_path = os.environ.get("PHOBERT_CHECKPOINT", "")
        if not checkpoint_path:
            default_ckpt = os.path.join(BASE, "checkpoints", "proposed_model_seed42")
            if os.path.exists(os.path.join(default_ckpt, "config.json")):
                checkpoint_path = default_ckpt

    if not checkpoint_path or not os.path.exists(checkpoint_path):
        print(f"  [INFO] Checkpoint PhoBERT chua co ({checkpoint_path}).")
        print("         -> Set bien moi truong PHOBERT_CHECKPOINT=<path>")
        print("         -> hoac truyen checkpoint_path khi goi load_phobert()")
        return None, None

    try:
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        import torch
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
        model.eval()
        print(f"  [OK] PhoBERT loaded tu: {checkpoint_path}")
        return model, tokenizer
    except Exception as e:
        print(f"  [WARN] Khong load duoc PhoBERT: {e}")
        return None, None


def step3_phobert_inference(text_segmented: str, model=None, tokenizer=None):
    """
    Chay inference PhoBERT.
    Neu khong co model, tra ve (None, None) — PENDING.
    """
    if model is None or tokenizer is None:
        return None, None

    try:
        import torch
        inputs = tokenizer(
            text_segmented, return_tensors="pt",
            truncation=True, max_length=256, padding=True
        )
        with torch.no_grad():
            outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=-1)[0]
        pred  = int(probs.argmax())
        conf  = float(probs[pred])
        return pred, conf
    except Exception as e:
        print(f"  [WARN] PhoBERT inference loi: {e}")
        return None, None


# ===========================================================================
# FULL PIPELINE
# ===========================================================================
def run_pipeline(raw_text: str, model=None, tokenizer=None) -> dict:
    """
    Chay toan bo pipeline:
      cau tho -> TeencodeNormalizer -> pyvi -> PhoBERT -> nhan
    Tra ve dict ghi lai ket qua tung buoc.
    """
    result = {
        "input_raw"         : raw_text,
        "step1_normalized"  : None,
        "step1_replacements": [],
        "step2_segmented"   : None,
        "step3_label_id"    : None,
        "step3_label_name"  : None,
        "step3_confidence"  : None,
        "pipeline_ok"       : False,
    }

    # Step 1 — TeencodeNormalizer
    norm, reps = step1_normalize(raw_text)
    result["step1_normalized"]    = norm
    result["step1_replacements"]  = reps

    # Step 2 — PyVi
    segmented = step2_tokenize_pyvi(norm)
    result["step2_segmented"] = segmented

    # Step 3 — PhoBERT
    label_id, conf = step3_phobert_inference(segmented, model, tokenizer)
    result["step3_label_id"]   = label_id
    result["step3_label_name"] = (
        LABEL_MAP.get(label_id, "PENDING (can GPU)")
        if label_id is not None else "PENDING (can GPU)"
    )
    result["step3_confidence"] = conf
    result["pipeline_ok"]      = label_id is not None

    return result


# ===========================================================================
# DEMO
# ===========================================================================
def run_demo(checkpoint_path: str = None):
    print("=" * 65)
    print(" INFERENCE PIPELINE DEMO")
    print(" (cau tho -> TeencodeNormalizer -> pyvi -> PhoBERT -> nhan)")
    print("=" * 65)

    # Thu load PhoBERT (neu co checkpoint)
    phobert_model, phobert_tokenizer = _load_phobert(checkpoint_path)

    sample_texts = [
        "ko thik cai nay chut nao het",
        "bai nay hay that su, cam on ban nhieu lam",
        "binh thuong thoi, khong co gi dac biet",
        "may co biet cai do nhin nham ra sao ko?",
        "tui lam het roi, dc roi nhe",
        "reaction cho co, chang co tam gi het",
        "san pham ok lam, giao hang nhanh, se mua lai",
        "chat luong te qua, that vong",
        "mk thay cung duoc, khong qua tot cung khong qua xau",
        "slow burn",
    ]

    rows = []
    for text in sample_texts:
        r = run_pipeline(text, phobert_model, phobert_tokenizer)
        rows.append(r)
        print(f"\n  Input    : {r['input_raw']}")
        print(f"  Normalize: {r['step1_normalized']}")
        if r["step1_replacements"]:
            print(f"  Replace  : {r['step1_replacements']}")
        print(f"  Segment  : {r['step2_segmented']}")
        print(f"  Label    : {r['step3_label_name']}")
        if r["step3_confidence"] is not None:
            print(f"  Conf     : {r['step3_confidence']:.4f}")

    df = pd.DataFrame(rows)
    out = os.path.join(OUT, "pipeline_demo_output.csv")
    df.to_csv(out, index=False, encoding="utf-8-sig")
    print(f"\n  -> Saved demo output: {out}")

    if phobert_model is None:
        print("\n  NOTE: Step 3 (PhoBERT) PENDING")
        print("        Can checkpoint tu Ni 2 (Hieu) up len Drive chung.")
        print("        Chay lai: python inference_pipeline.py")
        print("        Hoac: set PHOBERT_CHECKPOINT=<path> roi chay lai.")

    print("\nPipeline schema:")
    print("  [RAW TEXT]")
    print("      |")
    print("      v")
    print("  [TeencodeNormalizer (teencode_normalizer.py)] -- replacements")
    print("      |")
    print("      v")
    print("  [pyvi ViTokenizer] -- word segmentation")
    print("      |")
    print("      v")
    print("  [PhoBERT (vinai/phobert-base) + Classification Head]")
    print("      |")
    print("      v")
    print("  [LABEL: 0=Negative / 1=Neutral / 2=Positive] + confidence")


if __name__ == "__main__":
    # Truyen checkpoint_path neu co:
    # python inference_pipeline.py
    # hoac: set os.environ["PHOBERT_CHECKPOINT"] = r"path\to\checkpoint"
    checkpoint_path = os.environ.get("PHOBERT_CHECKPOINT", None)
    run_demo(checkpoint_path=checkpoint_path)
