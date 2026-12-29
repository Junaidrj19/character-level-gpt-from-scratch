import json
import torch
import numpy as np
from pathlib import Path

from model import GPTLanguageModel
from tokenizer import CharacterTokenizer
from dataset import TextDataset


# ============================================================
# 1. Configuration
# ============================================================

BATCH_SIZE = 64
BLOCK_SIZE = 64
EVAL_BATCHES = 200

SEED = 1234

ROOT = Path(__file__).parent

TOKENIZER_PATH = ROOT / "config" / "tokenizer.json"
VAL_PATH = ROOT / "data" / "shakespeare" / "val.txt"

FINETUNED_PATH = (
    ROOT / "checkpoints" / "best_finetuned_gpt.pt"
)

SCRATCH_PATH = (
    ROOT / "checkpoints" / "best_scratch_gpt.pt"
)

RESULTS_DIR = ROOT / "results"
RESULTS_PATH = RESULTS_DIR / "evaluation_results.json"
SAMPLES_PATH = RESULTS_DIR / "generated_samples.txt"


# ============================================================
# 2. Device
# ============================================================

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print("Using device:", device)


# ============================================================
# 3. Load tokenizer and validation dataset
# ============================================================

tokenizer = CharacterTokenizer.load(TOKENIZER_PATH)

val_dataset = TextDataset(
    text_path=VAL_PATH,
    tokenizer=tokenizer
)

print("Vocabulary size:", tokenizer.vocab_size)


# ============================================================
# 4. Load checkpoints
# ============================================================

print("\nLoading checkpoints...")

finetuned_checkpoint = torch.load(
    FINETUNED_PATH,
    map_location="cpu",
    weights_only=False
)

scratch_checkpoint = torch.load(
    SCRATCH_PATH,
    map_location="cpu",
    weights_only=False
)

finetuned_config = finetuned_checkpoint["model_config"]
scratch_config = scratch_checkpoint["model_config"]

if finetuned_config != scratch_config:
    raise ValueError("Model architectures do not match!")

if finetuned_config["vocab_size"] != tokenizer.vocab_size:
    raise ValueError("Tokenizer and finetuned model do not match!")

if scratch_config["vocab_size"] != tokenizer.vocab_size:
    raise ValueError("Scratch model and tokenizer do not match!")


# ============================================================
# 5. Initialize both models
# ============================================================

finetuned_model = GPTLanguageModel(
    **finetuned_config
).to(device)

scratch_model = GPTLanguageModel(
    **scratch_config
).to(device)

finetuned_model.load_state_dict(
    finetuned_checkpoint["model_state_dict"]
)

scratch_model.load_state_dict(
    scratch_checkpoint["model_state_dict"]
)

finetuned_model.eval()
scratch_model.eval()

print("Both models loaded successfully.")


# ============================================================
# 6. Create fixed validation batches
# ============================================================

print("\nPreparing fixed validation batches...")

rng = np.random.default_rng(SEED)

max_start = len(val_dataset.data) - BLOCK_SIZE - 1

if max_start <= 0:
    raise ValueError("Validation dataset is too small.")

# Generate identical starting positions for both models.
starts = rng.integers(
    0,
    max_start,
    size=(EVAL_BATCHES, BATCH_SIZE)
)

offsets = np.arange(BLOCK_SIZE + 1)

fixed_batches = []

for batch_starts in starts:

    indices = (
        batch_starts[:, None] +
        offsets[None, :]
    )

    batch = val_dataset.data[indices].astype(
        np.int64,
        copy=True
    )

    batch = torch.from_numpy(batch)

    x = batch[:, :-1].to(device)
    y = batch[:, 1:].to(device)

    fixed_batches.append((x, y))

print(f"Prepared {EVAL_BATCHES} identical evaluation batches.")


# ============================================================
# 7. Evaluate both models
# ============================================================

@torch.no_grad()
def evaluate_model(model, batches):

    model.eval()

    total_loss = 0.0

    for x, y in batches:

        _, loss = model(x, y)

        total_loss += loss.item()

    return total_loss / len(batches)


print("\nEvaluating finetuned GPT...")

finetuned_loss = evaluate_model(
    finetuned_model,
    fixed_batches
)

print("\nEvaluating scratch GPT...")

scratch_loss = evaluate_model(
    scratch_model,
    fixed_batches
)


# ============================================================
# 8. Compare results
# ============================================================

improvement = (
    (scratch_loss - finetuned_loss) /
    scratch_loss
) * 100

print("\n" + "=" * 60)
print("FINAL MODEL COMPARISON")
print("=" * 60)

print(f"Finetuned GPT validation loss: {finetuned_loss:.4f}")
print(f"Scratch GPT validation loss:   {scratch_loss:.4f}")

print(f"\nRelative loss reduction: {improvement:.2f}%")

if finetuned_loss < scratch_loss:

    print("\nRESULT: Pretraining improved validation performance.")

elif finetuned_loss > scratch_loss:

    print("\nRESULT: Scratch training performed better.")

else:

    print("\nRESULT: Both models achieved equal validation loss.")


# ============================================================
# 9. Generate samples using the same prompt
# ============================================================

print("\n" + "=" * 60)
print("GENERATED TEXT COMPARISON")
print("=" * 60)

prompt = "ROMEO:"

prompt_tokens = tokenizer.encode(prompt)

context = torch.tensor(
    [prompt_tokens],
    dtype=torch.long,
    device=device
)


def generate_sample(model):

    model.eval()

    # Reset RNG so both models use the same sampling seed.
    torch.manual_seed(2026)

    if device == "mps":
        torch.mps.manual_seed(2026)

    with torch.no_grad():

        generated = model.generate(
            context.clone(),
            max_new_tokens=500
        )

    return tokenizer.decode(
        generated[0].tolist()
    )


finetuned_sample = generate_sample(finetuned_model)
scratch_sample = generate_sample(scratch_model)

print("\nPRETRAINED + FINE-TUNED GPT:\n")

print(finetuned_sample)

print("\n" + "-" * 60)

print("\nSCRATCH GPT:\n")

print(scratch_sample)

print("\nEvaluation complete!")


# ============================================================
# 10. Save verified metrics and samples
# ============================================================

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

summary = {
    "evaluation": {
        "seed": SEED,
        "eval_batches": EVAL_BATCHES,
        "batch_size": BATCH_SIZE,
        "block_size": BLOCK_SIZE,
        "targets_evaluated": EVAL_BATCHES * BATCH_SIZE * BLOCK_SIZE,
        "validation_file": "data/shakespeare/val.txt",
        "device": device,
    },
    "model_config": finetuned_config,
    "finetuned": {
        "checkpoint": "checkpoints/best_finetuned_gpt.pt",
        "checkpoint_iteration": finetuned_checkpoint["iteration"],
        "checkpoint_best_val_loss": finetuned_checkpoint["best_val_loss"],
        "fixed_batch_val_loss": finetuned_loss,
    },
    "scratch": {
        "checkpoint": "checkpoints/best_scratch_gpt.pt",
        "checkpoint_iteration": scratch_checkpoint["iteration"],
        "checkpoint_best_val_loss": scratch_checkpoint["best_val_loss"],
        "fixed_batch_val_loss": scratch_loss,
    },
    "relative_loss_reduction_percent": improvement,
}

with open(RESULTS_PATH, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)

with open(SAMPLES_PATH, "w", encoding="utf-8") as f:
    f.write("Prompt: ROMEO:\n")
    f.write("Sampling seed: 2026\n")
    f.write("Max new tokens: 500\n\n")
    f.write("=== Pretrained + fine-tuned GPT ===\n")
    f.write(finetuned_sample)
    f.write("\n\n=== Scratch GPT ===\n")
    f.write(scratch_sample)
    f.write("\n")

print(f"\nSaved metrics: {RESULTS_PATH}")
print(f"Saved samples: {SAMPLES_PATH}")
