from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch

MODEL_PATH = "models/phobert/final_youtube_weighted"

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

print("Loading model...")
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)

model.eval()

text = "Sản phẩm này cũng bình thường, không có gì đặc biệt."

inputs = tokenizer(
    text,
    return_tensors="pt",
    truncation=True,
    padding=True,
    max_length=128
)

with torch.no_grad():
    outputs = model(**inputs)
    probabilities = torch.softmax(outputs.logits, dim=1)

labels = ["negative", "neutral", "positive"]
predicted = probabilities.argmax(dim=1).item()

print("\n===== RESULT =====")
print("Comment:", text)
print("Prediction:", labels[predicted])
print("Probabilities:", probabilities.tolist())