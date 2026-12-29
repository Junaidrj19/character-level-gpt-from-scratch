
import time
import numpy as np
import torch

from model import GPTLanguageModel
from tokenizer import CharacterTokenizer
from dataset import TextDataset

tokenizer = CharacterTokenizer.load(
    "config/tokenizer.json"
)

train_data = TextDataset(
    "data/pretraining/train.txt",
    tokenizer
)

device_list = ["cpu"]

if torch.backends.mps.is_available():
    device_list.append("mps")

configs = [
    (16, 32),
    (32, 64),
    (64, 64),
    (64, 128),
]

WARMUP = 20
STEPS = 100


def sync(device):
    if device == "mps":
        torch.mps.synchronize()


def benchmark(device, batch_size, block_size):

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

    def train_step():

        x, y = train_data.get_batch(
            batch_size,
            block_size,
            device
        )

        optimizer.zero_grad(set_to_none=True)

        _, loss = model(x, y)

        loss.backward()
        optimizer.step()

    for _ in range(WARMUP):
        train_step()

    sync(device)

    start = time.perf_counter()

    for _ in range(STEPS):
        train_step()

    sync(device)

    elapsed = time.perf_counter() - start

    tokens_per_second = (
        STEPS * batch_size * block_size / elapsed
    )

    del model, optimizer

    if device == "mps":
        torch.mps.synchronize()

    return elapsed / STEPS, tokens_per_second


print("\n===== GPT SCALING BENCHMARK =====")

for batch_size, block_size in configs:

    print(
        f"\nBatch: {batch_size}, Context: {block_size}"
    )

    for device in device_list:

        iteration_time, throughput = benchmark(
            device,
            batch_size,
            block_size
        )

        print(
            f"{device.upper():5} | "
            f"{iteration_time * 1000:.2f} ms/step | "
            f"{throughput:.0f} tokens/sec"
        )
