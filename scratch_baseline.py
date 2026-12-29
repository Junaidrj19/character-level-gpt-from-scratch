import torch
import numpy as np
from pathlib import Path
from datetime import datetime

from model import GPTLanguageModel
from tokenizer import CharacterTokenizer
from dataset import TextDataset
from history import log_metrics


# ============================================================
# 1. Configuration
# ============================================================

BATCH_SIZE = 64
BLOCK_SIZE = 64

MAX_ITERS = 5_000
EVAL_INTERVAL = 500
EVAL_ITERS = 50


N_EMBD = 64
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.0


LEARNING_RATE = 1e-4

SEED = 42


# ============================================================
# 2. Reproducibility
# ============================================================

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# 3. Device
# ============================================================

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Using device: {device}")


# ============================================================
# Paths
# ============================================================

ROOT = Path(__file__).parent

TRAIN_PATH = ROOT / "data" / "shakespeare" / "train.txt"
VAL_PATH = ROOT / "data" / "shakespeare" / "val.txt"

TOKENIZER_PATH = ROOT / "config" / "tokenizer.json"

CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

SCRATCH_PATH = CHECKPOINT_DIR / "best_scratch_gpt.pt"

HISTORY_PATH = ROOT / "logs" / "scratch_history.csv"

# ============================================================
# Load tokenizer
# ============================================================

print("\nLoading pretrained tokenizer...")

tokenizer = CharacterTokenizer.load(TOKENIZER_PATH)

print("Vocabulary size:", tokenizer.vocab_size)



# ============================================================
# Load Shakespeare datasets
# ============================================================

print("\nLoading Shakespeare training dataset...")

train_dataset = TextDataset(
    text_path=TRAIN_PATH,
    tokenizer=tokenizer
)

print("\nLoading Shakespeare validation dataset...")

val_dataset = TextDataset(
    text_path=VAL_PATH,
    tokenizer=tokenizer
)


print("\nInitializing scratch GPT model...")

model_config = {
    "vocab_size": tokenizer.vocab_size,
    "n_embd": N_EMBD,
    "n_head": N_HEAD,
    "n_layer": N_LAYER,
    "block_size": BLOCK_SIZE,
    "dropout": DROPOUT,
}

model = GPTLanguageModel(**model_config).to(device)

total_params = sum(
    p.numel() for p in model.parameters()
)

print(f"Model parameters: {total_params:,}")

# ============================================================
# 9. Create a FRESH optimizer
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

# IMPORTANT:
# We intentionally do not load the pretraining optimizer state.
# Fine-tuning starts with a fresh optimizer.


# ============================================================
# 10. Evaluation
# ============================================================

@torch.no_grad()
def estimate_loss():

    model.eval()

    results = {}

    for split, dataset in [
        ("train", train_dataset),
        ("val", val_dataset)
    ]:

        losses = torch.zeros(EVAL_ITERS)

        for k in range(EVAL_ITERS):

            x, y = dataset.get_batch(
                batch_size=BATCH_SIZE,
                block_size=BLOCK_SIZE,
                device=device
            )

            _, loss = model(x, y)

            losses[k] = loss.item()

        results[split] = losses.mean().item()

    model.train()

    return results


# ============================================================
# 11. Save checkpoint
# ============================================================

def save_checkpoint(path, iteration, best_val_loss):

    checkpoint_data = {
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "model_config": model_config,
        "best_val_loss": best_val_loss,
        "training_config": {
            "batch_size": BATCH_SIZE,
            "block_size": BLOCK_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_iters": MAX_ITERS,
            "eval_interval": EVAL_INTERVAL,
            "eval_iters": EVAL_ITERS,
        }
    }

    torch.save(checkpoint_data, path)


# ============================================================
# 12. Fine-tuning loop
# ============================================================

print("\nStarting Shakespeare scratch training...")
print("=" * 60)

best_val_loss = float("inf")

start_time = datetime.now()
first_eval = True

for iteration in range(MAX_ITERS):

    if iteration % EVAL_INTERVAL == 0:

        losses = estimate_loss()

        train_loss = losses["train"]
        val_loss = losses["val"]

        elapsed = datetime.now() - start_time

        print(
            f"Step {iteration:5d} | "
            f"Train loss: {train_loss:.4f} | "
            f"Val loss: {val_loss:.4f} | "
            f"Time: {elapsed}"
        )

        log_metrics(
            HISTORY_PATH,
            {
                "step": iteration,
                "train_loss": train_loss,
                "val_loss": val_loss,
            },
            reset=first_eval,
        )
        first_eval = False

        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                SCRATCH_PATH,
                iteration,
                best_val_loss
            )

            print("  New best scratch model saved!")

    x, y = train_dataset.get_batch(
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        device=device
    )

    _, loss = model(x, y)

    optimizer.zero_grad(set_to_none=True)

    loss.backward()

    optimizer.step()


# ============================================================
# 13. Final evaluation
# ============================================================

final_losses = estimate_loss()

print("\n" + "=" * 60)
print("SCRATCH TRAINING COMPLETE")
print("=" * 60)

print(f"Final training loss:   {final_losses['train']:.4f}")
print(f"Final validation loss: {final_losses['val']:.4f}")
print(f"Best validation loss:  {best_val_loss:.4f}")

print("\nSaved:", SCRATCH_PATH)


# ============================================================
# 14. Generate Shakespeare text
# ============================================================

print("\nGenerating Shakespeare sample...\n")

model.eval()

start_token = tokenizer.stoi.get("\n", 0)

context = torch.tensor(
    [[start_token]],
    dtype=torch.long,
    device=device
)

with torch.no_grad():

    generated_tokens = model.generate(
        context,
        max_new_tokens=500
    )

generated_text = tokenizer.decode(
    generated_tokens[0].tolist()
)

print(generated_text)
