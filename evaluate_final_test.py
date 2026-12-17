
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from transformers import AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)
from tqdm import tqdm

MODEL_PATH = "models/phobert/final_youtube_weighted"
TEST_PATH = "data/UIT-VSFC_test.csv"

MAX_LENGTH = 128
BATCH_SIZE = 8
NEUTRAL_BIAS = 1.05

LABELS = ["negative", "neutral", "positive"]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# Load dataset
df = pd.read_csv(TEST_PATH)

print("Columns:", df.columns.tolist())
print("Test samples:", len(df))

texts = df["text"].fillna("").astype(str).tolist()

label_map = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

targets = (
    df["label"].astype(str).str.lower()
    .map(label_map)
)

if targets.isna().any():
    raise ValueError("Invalid labels in test dataset!")

targets = targets.to_numpy()

# Load model
print("\nLoading model...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
).to(DEVICE)

model.eval()

# Predict
all_logits = []

with torch.no_grad():
    for start in tqdm(range(0, len(texts), BATCH_SIZE)):
        batch = texts[start:start + BATCH_SIZE]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to(DEVICE)

        outputs = model(**inputs)
        all_logits.append(outputs.logits.cpu())

logits = torch.cat(all_logits).numpy()

# Apply neutral bias
logits[:, 1] += NEUTRAL_BIAS

predictions = logits.argmax(axis=1)

# Metrics
accuracy = accuracy_score(targets, predictions)
macro_f1 = f1_score(
    targets,
    predictions,
    average="macro",
    zero_division=0
)

print("\n===== FINAL TEST RESULTS =====")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nClassification Report:")
print(classification_report(
    targets,
    predictions,
    labels=[0, 1, 2],
    target_names=LABELS,
    zero_division=0
))

# Confusion Matrix
cm = confusion_matrix(
    targets,
    predictions,
    labels=[0, 1, 2]
)

print("\nConfusion Matrix:")
print(cm)

plt.figure(figsize=(7, 5))
plt.imshow(cm, interpolation="nearest", cmap="Blues")
plt.colorbar()

plt.xticks(range(3), LABELS)
plt.yticks(range(3), LABELS)

for i in range(3):
    for j in range(3):
        plt.text(j, i, str(cm[i, j]),
                 ha="center", va="center")

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("PhoBERT - Final Test Confusion Matrix")
plt.tight_layout()
plt.savefig("final_test_confusion_matrix.png", dpi=300)
plt.show()

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("PhoBERT - Final Test Confusion Matrix")
plt.tight_layout()
plt.savefig("final_test_confusion_matrix.png", dpi=300)
plt.show()

# Save predictions
df["predicted_label"] = [
    LABELS[p] for p in predictions
]

df.to_csv(
    "final_test_predictions.csv",
    index=False,
    encoding="utf-8-sig"
)

print("\nSaved:")
print("- final_test_confusion_matrix.png")
print("- final_test_predictions.csv")
