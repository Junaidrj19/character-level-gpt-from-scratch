
from datasets import load_dataset
from pathlib import Path

# Dataset directory
DATA_DIR = Path("data/pretraining")
DATA_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading WikiText-103...")

dataset = load_dataset(
    "Salesforce/wikitext",
    "wikitext-103-raw-v1"
)

# Save individual splits as plain text
for split in ["train", "validation", "test"]:

    print(f"Processing {split} split...")

    texts = dataset[split]["text"]

    output_path = DATA_DIR / f"{split}.txt"

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(texts))

    print(f"Saved: {output_path}")
    print(f"Rows: {len(texts):,}")

print("Dataset download and preparation complete!")
