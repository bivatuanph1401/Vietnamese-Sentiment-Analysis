
import torch
import pandas as pd
import numpy as np

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm

# =========================
# CONFIG
# =========================

TEST_PATH = "data/UIT-VSFC_test.csv"

MODELS = {
    "MODEL CU": "models/phobert/final_youtube_weighted",
    "MODEL MOI (0.65)": "models/phobert/final_youtube_weighted_065"
}

LABELS = ["negative", "neutral", "positive"]
LABEL2ID = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

MAX_LENGTH = 128
BATCH_SIZE = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =========================
# LOAD TEST DATA
# =========================

df = pd.read_csv(TEST_PATH)
df = df.dropna(subset=["text", "label"])

texts = df["text"].astype(str).tolist()
y_true = [
    LABEL2ID[str(label).strip().lower()]
    for label in df["label"]
]

print("Test samples:", len(texts))
print("Device:", DEVICE)


# =========================
# EVALUATE FUNCTION
# =========================

def evaluate_model(model_name, model_path):

    print("\n" + "=" * 60)
    print("EVALUATING:", model_name)
    print("=" * 60)

    tokenizer = AutoTokenizer.from_pretrained(model_path)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path
    ).to(DEVICE)

    model.eval()

    predictions = []

    for start in tqdm(range(0, len(texts), BATCH_SIZE)):

        batch_texts = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        )

        inputs = {
            key: value.to(DEVICE)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = model(**inputs)
            batch_predictions = torch.argmax(
                outputs.logits,
                dim=1
            )

        predictions.extend(
            batch_predictions.cpu().numpy().tolist()
        )

    accuracy = accuracy_score(y_true, predictions)

    macro_f1 = f1_score(
        y_true,
        predictions,
        average="macro"
    )

    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            predictions,
            labels=[0, 1, 2],
            target_names=LABELS,
            digits=4,
            zero_division=0
        )
    )

    print("Confusion Matrix:")
    print(
        confusion_matrix(
            y_true,
            predictions,
            labels=[0, 1, 2]
        )
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return accuracy, macro_f1


# =========================
# RUN COMPARISON
# =========================

results = {}

for name, path in MODELS.items():
    results[name] = evaluate_model(name, path)

print("\n" + "=" * 60)
print("FINAL COMPARISON")
print("=" * 60)

for name, (accuracy, macro_f1) in results.items():
    print(
        f"{name}: "
        f"Accuracy={accuracy:.4f} | "
        f"Macro F1={macro_f1:.4f}"
    )
