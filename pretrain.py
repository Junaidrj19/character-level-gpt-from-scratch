import torch
import torch.nn as nn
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

MAX_ITERS = 30_000
EVAL_INTERVAL = 500
EVAL_ITERS = 50

LEARNING_RATE = 3e-4

N_EMBD = 64
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.0

SEED = 42


# ============================================================
# 2. Reproducibility
# ============================================================

torch.manual_seed(SEED)
np.random.seed(SEED)


# ============================================================
# 3. Device selection
# ============================================================

if torch.backends.mps.is_available():
    device = "mps"
elif torch.cuda.is_available():
    device = "cuda"
else:
    device = "cpu"

print(f"Using device: {device}")


# ============================================================
# 4. Project paths
# ============================================================

ROOT = Path(__file__).parent

TRAIN_PATH = ROOT / "data" / "pretraining" / "train.txt"
VAL_PATH = ROOT / "data" / "pretraining" / "validation.txt"

TOKENIZER_PATH = ROOT / "config" / "tokenizer.json"

CHECKPOINT_DIR = ROOT / "checkpoints"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

HISTORY_PATH = ROOT / "logs" / "pretrain_history.csv"


# ============================================================
# 5. Load tokenizer
# ============================================================

print("\nLoading tokenizer...")

if not TOKENIZER_PATH.exists():
    raise FileNotFoundError(
        f"Tokenizer not found: {TOKENIZER_PATH}"
    )

tokenizer = CharacterTokenizer.load(TOKENIZER_PATH)

print(f"Vocabulary size: {tokenizer.vocab_size}")


# ============================================================
# 6. Load datasets
# ============================================================

print("\nLoading training dataset...")

train_dataset = TextDataset(
    text_path=TRAIN_PATH,
    tokenizer=tokenizer
)

print("\nLoading validation dataset...")

val_dataset = TextDataset(
    text_path=VAL_PATH,
    tokenizer=tokenizer
)


# ============================================================
# 7. Create model
# ============================================================

print("\nInitializing GPT model...")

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
# 8. Optimizer
# ============================================================

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=LEARNING_RATE
)

best_val_loss = float("inf")

# ============================================================
# Resume previous training
# ============================================================

checkpoint_path = CHECKPOINT_DIR / "latest_checkpoint.pt"

start_iteration = 0

if checkpoint_path.exists():

    print("\nLoading previous checkpoint...")

    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    optimizer.load_state_dict(
        checkpoint["optimizer_state_dict"]
    )

    start_iteration = checkpoint["iteration"] 

    best_val_loss = checkpoint["best_val_loss"]

    # Lower learning rate for continued training
    for param_group in optimizer.param_groups:
        param_group["lr"] = 3e-4

    print("Resuming from iteration:", start_iteration)
    print("Previous best validation loss:", best_val_loss)

# ============================================================
# 9. Estimate loss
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
# 10. Checkpoint saving
# ============================================================

def save_checkpoint(path, iteration, best_val_loss):

    checkpoint = {
        "iteration": iteration,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "model_config": model_config,
        "training_config": {
            "batch_size": BATCH_SIZE,
            "block_size": BLOCK_SIZE,
            "learning_rate": LEARNING_RATE,
            "max_iters": MAX_ITERS,
            "eval_interval": EVAL_INTERVAL,
            "eval_iters": EVAL_ITERS,
        },
        "best_val_loss": best_val_loss,
    }

    torch.save(checkpoint, path)


# ============================================================
# 11. Training loop
# ============================================================

print("\nStarting pretraining...")
print("=" * 60)


start_time = datetime.now()
first_eval = True

for iteration in range(start_iteration, MAX_ITERS):

    # Evaluate periodically
    if iteration % EVAL_INTERVAL == 0 or iteration == MAX_ITERS - 1:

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
            reset=first_eval and start_iteration == 0,
        )
        first_eval = False

        # Save best model
        if val_loss < best_val_loss:

            best_val_loss = val_loss

            save_checkpoint(
                CHECKPOINT_DIR / "best_pretrained_gpt.pt",
                iteration,
                best_val_loss
            )

            print("  New best model saved!")

        # Save latest checkpoint once, with the updated best loss
        save_checkpoint(
            CHECKPOINT_DIR / "latest_checkpoint.pt",
            iteration,
            best_val_loss
        )

    # Get training batch
    x, y = train_dataset.get_batch(
        batch_size=BATCH_SIZE,
        block_size=BLOCK_SIZE,
        device=device
    )

    # Forward pass
    logits, loss = model(x, y)

    # Backpropagation
    optimizer.zero_grad(set_to_none=True)


    loss.backward()

    optimizer.step()


# ============================================================
# 12. Final evaluation
# ============================================================

final_losses = estimate_loss()

print("\n" + "=" * 60)
print("PRETRAINING COMPLETE")
print("=" * 60)

print(f"Final training loss:   {final_losses['train']:.4f}")
print(f"Final validation loss: {final_losses['val']:.4f}")
print(f"Best validation loss:  {best_val_loss:.4f}")

print("\nCheckpoints saved in:", CHECKPOINT_DIR)

print("\nFiles:")
print("- latest_checkpoint.pt")
print("- best_pretrained_gpt.pt")


# ============================================================
# 13. Generate a sample
# ============================================================

print("\nGenerating sample text...\n")

model.eval()

context = torch.zeros((1, 1), dtype=torch.long, device=device)

with torch.no_grad():

    generated_tokens = model.generate(
        context,
        max_new_tokens=500
    )

generated_text = tokenizer.decode(
    generated_tokens[0].tolist()
)

print(generated_text)