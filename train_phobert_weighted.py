
import os
import copy
import pandas as pd
import torch

from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from torch.optim import AdamW
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report
)

# =========================
# 1. Configuration
# =========================

MODEL_NAME = "vinai/phobert-base"

MAX_LENGTH = 128
BATCH_SIZE = 4
EPOCHS = 2
LEARNING_RATE = 2e-5

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

UIT_TRAIN_PATH = "data/UIT-VSFC_train.csv"
YOUTUBE_TRAIN_PATH = "data/youtube_train_80.csv"
VALID_PATH = "data/clean/valid.csv"

FINAL_DIR = "models/phobert/final_youtube_weighted"

os.makedirs(FINAL_DIR, exist_ok=True)

label2id = {
    "negative": 0,
    "neutral": 1,
    "positive": 2
}

id2label = {
    0: "negative",
    1: "neutral",
    2: "positive"
}

LABEL_ORDER = ["negative", "neutral", "positive"]

print("=" * 60)
print("PHOBERT - CLASS WEIGHTED TRAINING")
print("=" * 60)
print("Device:", DEVICE)
print("Model:", MODEL_NAME)


# =========================
# 2. Load and clean data
# =========================

uit_train_df = pd.read_csv(UIT_TRAIN_PATH)
youtube_train_df = pd.read_csv(YOUTUBE_TRAIN_PATH)
valid_df = pd.read_csv(VALID_PATH)


def clean_dataframe(df, name):

    required = {"text", "label"}

    if not required.issubset(df.columns):
        raise ValueError(
            f"{name} must contain text and label columns."
        )

    df = df[["text", "label"]].copy()

    df.dropna(subset=["text", "label"], inplace=True)

    df["text"] = df["text"].astype(str).str.strip()

    df["label"] = (
        df["label"]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    df = df[df["text"] != ""].copy()

    invalid = set(df["label"]) - set(label2id.keys())

    if invalid:
        raise ValueError(
            f"Invalid labels in {name}: {invalid}"
        )

    return df.reset_index(drop=True)


uit_train_df = clean_dataframe(
    uit_train_df,
    "UIT-VSFC train"
)

youtube_train_df = clean_dataframe(
    youtube_train_df,
    "YouTube train"
)

valid_df = clean_dataframe(
    valid_df,
    "Validation"
)


# =========================
# 3. Combine training data
# =========================

train_df = pd.concat(
    [uit_train_df, youtube_train_df],
    ignore_index=True
)

train_df = train_df.sample(
    frac=1,
    random_state=42
).reset_index(drop=True)


print("\n" + "=" * 60)
print("DATASET INFORMATION")
print("=" * 60)

print("UIT-VSFC:", len(uit_train_df))
print("YouTube:", len(youtube_train_df))
print("Combined:", len(train_df))
print("Validation:", len(valid_df))


print("\n===== YOUTUBE LABEL DISTRIBUTION =====")
print(youtube_train_df["label"].value_counts())

print("\n===== UIT LABEL DISTRIBUTION =====")
print(uit_train_df["label"].value_counts())

print("\n===== COMBINED LABEL DISTRIBUTION =====")

combined_counts = (
    train_df["label"]
    .value_counts()
    .reindex(LABEL_ORDER, fill_value=0)
)

print(combined_counts)

print("\n===== COMBINED LABEL PERCENTAGE =====")

print(
    (combined_counts / len(train_df) * 100).round(2)
)

print("\n===== VALIDATION DISTRIBUTION =====")

print(
    valid_df["label"]
    .value_counts()
    .reindex(LABEL_ORDER, fill_value=0)
)


# =========================
# 4. Calculate class weights
# =========================

counts = train_df["label"].value_counts()

total = len(train_df)
num_classes = len(label2id)

class_weights = []

for label in LABEL_ORDER:

    if counts[label] == 0:
        raise ValueError(
            f"No training samples found for label: {label}"
        )

    weight = total / (
        num_classes * counts[label]
    )

    class_weights.append(weight)


print("\n" + "=" * 60)
print("CLASS WEIGHTS")
print("=" * 60)

for label, weight in zip(
    LABEL_ORDER,
    class_weights
):
    print(f"{label:<10}: {weight:.6f}")


class_weights = []

for label in ["negative", "neutral", "positive"]:
    weight = total / (num_classes * counts[label])

    if label == "neutral":
        weight *= 0.65

    class_weights.append(weight)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=DEVICE
)

print("\nPyTorch class weights:", class_weights.tolist())


# =========================
# 5. Dataset
# =========================

class SentimentDataset(Dataset):

    def __init__(self, dataframe, tokenizer):

        self.texts = dataframe["text"].tolist()

        self.labels = [
            label2id[label]
            for label in dataframe["label"].tolist()
        ]

        self.tokenizer = tokenizer

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoding = self.tokenizer(
            self.texts[index],
            truncation=True,
            padding="max_length",
            max_length=MAX_LENGTH,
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


# =========================
# 6. Tokenizer and loaders
# =========================

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(
    MODEL_NAME
)

train_dataset = SentimentDataset(
    train_df,
    tokenizer
)

valid_dataset = SentimentDataset(
    valid_df,
    tokenizer
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

valid_loader = DataLoader(
    valid_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# =========================
# 7. Load original PhoBERT
# =========================

print("\nLoading original PhoBERT...")

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    id2label=id2label,
    label2id=label2id
)

model.to(DEVICE)

optimizer = AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

loss_function = torch.nn.CrossEntropyLoss(
    weight=class_weights
)

print("Model loaded successfully.")


# =========================
# 8. Training
# =========================

best_macro_f1 = -1.0
best_model_state = None

for epoch in range(EPOCHS):

    print("\n" + "=" * 60)
    print(f"EPOCH {epoch + 1}/{EPOCHS}")
    print("=" * 60)

    model.train()

    total_loss = 0.0

    for step, batch in enumerate(
        train_loader,
        start=1
    ):

        batch = {
            key: value.to(DEVICE)
            for key, value in batch.items()
        }

        optimizer.zero_grad()

        outputs = model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"]
        )

        loss = loss_function(
            outputs.logits,
            batch["labels"]
        )

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

        if step % 100 == 0 or step == len(train_loader):

            print(
                f"Step {step}/{len(train_loader)} "
                f"- Loss: {loss.item():.4f}"
            )

    avg_loss = total_loss / len(train_loader)

    print(
        f"\nAverage Training Loss: {avg_loss:.4f}"
    )


    # =========================
    # 9. Validation
    # =========================

    print("\nValidating...")

    model.eval()

    predictions = []
    true_labels = []

    with torch.no_grad():

        for batch in valid_loader:

            labels = batch["labels"].to(DEVICE)

            inputs = {
                key: value.to(DEVICE)
                for key, value in batch.items()
                if key != "labels"
            }

            outputs = model(**inputs)

            preds = torch.argmax(
                outputs.logits,
                dim=1
            )

            predictions.extend(
                preds.cpu().tolist()
            )

            true_labels.extend(
                labels.cpu().tolist()
            )

    accuracy = accuracy_score(
        true_labels,
        predictions
    )

    macro_f1 = f1_score(
        true_labels,
        predictions,
        average="macro",
        zero_division=0
    )

    print("\n===== VALIDATION RESULTS =====")

    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro F1: {macro_f1:.4f}")

    print("\nClassification report:")

    print(
        classification_report(
            true_labels,
            predictions,
            labels=[0, 1, 2],
            target_names=LABEL_ORDER,
            digits=4,
            zero_division=0
        )
    )


    # =========================
    # 10. Save best model
    # =========================

    if macro_f1 > best_macro_f1:

        best_macro_f1 = macro_f1

        best_model_state = copy.deepcopy(
            model.state_dict()
        )

        model.save_pretrained(FINAL_DIR)

        tokenizer.save_pretrained(FINAL_DIR)

        print("\nNew best model saved!")


# =========================
# 11. Training complete
# =========================

print("\n" + "=" * 60)
print("TRAINING COMPLETE")
print("=" * 60)

print(
    f"Best validation Macro F1: {best_macro_f1:.4f}"
)

print("Final model:", FINAL_DIR)
