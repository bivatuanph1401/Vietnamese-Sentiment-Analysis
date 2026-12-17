import pandas as pd

uit = pd.read_csv("data/UIT-VSFC_train.csv")
youtube = pd.read_csv("data/youtube_train_80.csv")

combined = pd.concat([uit, youtube], ignore_index=True)

counts = combined["label"].value_counts()

print("===== COMBINED TRAIN DISTRIBUTION =====")
print(counts)

print("\n===== PERCENTAGE =====")
print((counts / len(combined) * 100).round(2))

print("\nTotal samples:", len(combined))