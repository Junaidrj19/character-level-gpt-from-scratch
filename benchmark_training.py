
import time
import numpy as np
import torch

from model import GPTLanguageModel
from tokenizer import CharacterTokenizer
from dataset import TextDataset

# Configuration
batch_size = 16
block_size = 32
warmup_steps = 50
benchmark_steps = 500

device = (
    "mps" if torch.backends.mps.is_available()
    else "cpu"
)

# Load tokenizer and dataset
tokenizer = CharacterTokenizer.load(
    "config/tokenizer.json"
)

train_data = TextDataset(
    "data/pretraining/train.txt",
    tokenizer
)

print("Device:", device)


def synchronize(device):
    if device == "mps":
        torch.mps.synchronize()


def benchmark(device):

    print(f"\nBenchmarking {device.upper()}")

    torch.manual_seed(42)
    np.random.seed(42)

    model = GPTLanguageModel(
        vocab_size=tokenizer.vocab_size,
        n_embd=64,
        n_head=4,
        n_layer=4,
        block_size=block_size,
        dropout=0.0
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3
    )

    model.train()

    # Warmup
    for _ in range(warmup_steps):

        x, y = train_data.get_batch(
            batch_size, block_size, device
        )

        optimizer.zero_grad(set_to_none=True)

        logits, loss = model(x, y)

        loss.backward()
        optimizer.step()

    synchronize(device)

    # Benchmark
    start = time.perf_counter()

    for _ in range(benchmark_steps):

        x, y = train_data.get_batch(
            batch_size, block_size, device
        )

        optimizer.zero_grad(set_to_none=True)

        logits, loss = model(x, y)

        loss.backward()
        optimizer.step()

    synchronize(device)

    elapsed = time.perf_counter() - start

    tokens = benchmark_steps * batch_size * block_size

    print("Total time:", round(elapsed, 3), "seconds")
    print("Time per iteration:", round(
        elapsed / benchmark_steps, 5
    ), "seconds")

    print("Tokens per second:", round(
        tokens / elapsed
    ))

    print("Final loss:", loss.item())

    return elapsed


# CPU benchmark
cpu_time = benchmark("cpu")

# MPS benchmark
if torch.backends.mps.is_available():

    mps_time = benchmark("mps")

    print("\nMPS speedup:", round(
        cpu_time / mps_time, 2
    ), "x")
