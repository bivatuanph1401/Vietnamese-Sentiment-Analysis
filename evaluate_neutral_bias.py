
import torch
import pandas as pd
import numpy as np

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification
)
from sklearn.metrics import accuracy_score, f1_score, classification_report
from torch.utils.data import Dataset, DataLoader
from tqdm import tqdm

# ==============================
# CONFIG
# ==============================

MODEL_PATH = "models/phobert/final_youtube_weighted"
VALID_PATH = "data/clean/valid.csv"

MAX_LENGTH = 128
BATCH_SIZE = 8

LABELS = ["negative", "neutral", "positive"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ==============================
# LOAD DATA
# ==============================

df = pd.read_csv(VALID_PATH)

print("Dataset columns:", df.columns.tolist())
print("Validation samples:", len(df))

# Đổi tên 2 cột nếu CSV của bạn không dùng text và label
texts = df["text"].fillna("").astype(str).tolist()

label_map = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

targets = df["label"].astype(str).str.lower().map(label_map)

if targets.isna().any():
    raise ValueError("Dataset chứa label không hợp lệ!")

targets = targets.tolist()


# ==============================
# LOAD MODEL
# ==============================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
).to(DEVICE)

model.eval()


# ==============================
# PREDICT LOGITS
# ==============================

all_logits = []

with torch.no_grad():
    for start in tqdm(range(0, len(texts), BATCH_SIZE)):
        batch_texts = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to(DEVICE)

        outputs = model(**inputs)
        all_logits.append(outputs.logits.cpu())

logits = torch.cat(all_logits, dim=0).numpy()
targets = np.array(targets)


# ==============================
# TEST NEUTRAL BIAS
# ==============================

print("\n===== NEUTRAL BIAS EXPERIMENT =====")

results = []

for bias in np.arange(1.04, 1.081, 0.001):
    adjusted_logits = logits.copy()

    # Tăng điểm dự đoán cho class neutral
    adjusted_logits[:, 1] += bias

    predictions = adjusted_logits.argmax(axis=1)

    accuracy = accuracy_score(targets, predictions)
    macro_f1 = f1_score(
        targets,
        predictions,
        average="macro",
        zero_division=0
    )

    report = classification_report(
        targets,
        predictions,
        labels=[0, 1, 2],
        target_names=LABELS,
        output_dict=True,
        zero_division=0
    )

    neutral = report["neutral"]

    results.append({
        "bias": round(float(bias), 2),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "neutral_precision": neutral["precision"],
        "neutral_recall": neutral["recall"],
        "neutral_f1": neutral["f1-score"]
    })

result_df = pd.DataFrame(results)

print(result_df.to_string(index=False))

result_df.to_csv(
    "results_neutral_bias.csv",
    index=False
)

best = result_df.loc[result_df["macro_f1"].idxmax()]

print("\n===== BEST MACRO F1 =====")
print(best)

print("\nSaved: results_neutral_bias.csv")
