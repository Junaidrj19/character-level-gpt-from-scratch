from pathlib import Path

for filename in ["train.txt", "validation.txt", "test.txt"]:
    file_path = Path("data/pretraining") / filename
    if not file_path.exists():
        print(f"File not found: {file_path}")
        continue

    with open(file_path, "r", encoding="utf-8") as f:
        lines = f.readlines()

    num_lines = len(lines)
    num_chars = sum(len(line) for line in lines)

    print(f"{filename}:")
    print(f"  Number of lines: {num_lines:,}")
    print(f"  Number of characters: {num_chars:,}")