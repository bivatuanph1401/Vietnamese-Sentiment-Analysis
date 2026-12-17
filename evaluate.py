
import torch
import pandas as pd

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# =========================
# 1. Configuration
# =========================

MODEL_PATH = "models/phobert/final_youtube_finetune"
TEST_PATH = "data/UIT-VSFC_test.csv"

MAX_LENGTH = 128
BATCH_SIZE = 16

LABEL_NAMES = ["negative", "neutral", "positive"]

# Original UIT-VSFC labels:
# 1 = negative, 2 = neutral, 3 = positive
LABEL_MAP = {
    1: 0,
    2: 1,
    3: 2,
    "1": 0,
    "2": 1,
    "3": 2,
    "negative": 0,
    "neutral": 1,
    "positive": 2,
    "neg": 0,
    "neu": 1,
    "pos": 2
}

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)


# =========================
# 2. Load test data
# =========================

df = pd.read_csv(TEST_PATH)

print("Test data shape:", df.shape)
print("Columns:", df.columns.tolist())

# Find text and label columns
text_col = next(
    (c for c in ["text", "sentence", "comment", "content"]
     if c in df.columns),
    None
)

label_col = next(
    (c for c in ["label", "sentiment"]
     if c in df.columns),
    None
)

if text_col is None or label_col is None:
    raise ValueError("Cannot find text or label column in test CSV.")

df = df[[text_col, label_col]].dropna().copy()

def convert_label(value):
    key = str(value).strip().lower()

    if key in LABEL_MAP:
        return LABEL_MAP[key]

    raise ValueError(f"Unknown label: {value}")

df["label"] = df[label_col].apply(convert_label)
df["text"] = df[text_col].astype(str)

texts = df["text"].tolist()
labels = df["label"].tolist()

print("Number of test samples:", len(texts))


# =========================
# 3. Load tokenizer and model
# =========================

print("\nLoading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading model...")
model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_PATH
)

model.to(device)
model.eval()


# =========================
# 4. Dataset
# =========================

class SentimentDataset(Dataset):
    def __init__(self, texts, labels, tokenizer):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):
        encoding = self.tokenizer(
            self.texts[index],
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )

        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long
            )
        }


dataset = SentimentDataset(texts, labels, tokenizer)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# =========================
# 5. Evaluate
# =========================

all_predictions = []
all_labels = []

print("\nEvaluating model...")

with torch.no_grad():
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)

        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask
        )

        predictions = torch.argmax(
            outputs.logits,
            dim=1
        )

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            batch["labels"].numpy()
        )


# =========================
# 6. Results
# =========================

accuracy = accuracy_score(all_labels, all_predictions)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro"
)

print("\n===== TEST RESULTS =====")
print(f"Accuracy: {accuracy:.4f}")
print(f"Macro F1: {macro_f1:.4f}")

print("\nClassification report:")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=[0, 1, 2],
        target_names=LABEL_NAMES,
        digits=4,
        zero_division=0
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        all_labels,
        all_predictions,
        labels=[0, 1, 2]
    )
)
