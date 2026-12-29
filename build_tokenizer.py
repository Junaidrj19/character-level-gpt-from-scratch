from tokenizer import CharacterTokenizer
from pathlib import Path

# Load both datasets
with open("data/pretraining/train.txt", encoding="utf-8") as f:
    pretrain_text = f.read()

with open("data/pretraining/validation.txt", encoding="utf-8") as f:
    validation_text = f.read()


# Construct shared tokenizer
tokenizer = CharacterTokenizer(
    pretrain_text + validation_text
)

Path("config").mkdir(exist_ok=True)

# Save tokenizer
tokenizer.save("config/tokenizer.json")

print("Vocabulary created successfully!")
print("Vocabulary size:", tokenizer.vocab_size)

print("\nSample mappings:")
for ch, idx in list(tokenizer.stoi.items())[:20]:
    print(repr(ch), "->", idx)
