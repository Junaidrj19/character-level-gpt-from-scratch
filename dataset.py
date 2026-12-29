
import numpy as np
import torch


class TextDataset:

    def __init__(self, text_path, tokenizer):

        # Choose the smallest suitable integer type
        if tokenizer.vocab_size <= 256:
            dtype = np.uint8
        elif tokenizer.vocab_size <= 65536:
            dtype = np.uint16
        else:
            dtype = np.uint32

        # Encode directly into NumPy without creating
        # an enormous intermediate Python list.
        with open(text_path, "r", encoding="utf-8") as f:

            self.data = np.fromiter(
                (
                    tokenizer.stoi[ch]
                    for line in f
                    for ch in line
                ),
                dtype=dtype
            )

        print(f"Loaded: {text_path}")
        print(f"Characters: {len(self.data):,}")
        print(
            f"Memory usage: "
            f"{self.data.nbytes / (1024**2):.2f} MB"
        )

    def get_batch(self, batch_size, block_size, device):

        if len(self.data) <= block_size:
            raise ValueError("Dataset is smaller than block_size.")

        # Random starting positions
        ix = np.random.randint(
            0,
            len(self.data) - block_size,
            size=batch_size
        )

        offsets = np.arange(block_size + 1)

        indices = (
            ix[:, None] + offsets[None, :]
        )

        batch = self.data[indices].astype(np.int64)

        batch = torch.from_numpy(batch)

        x = batch[:, :-1]
        y = batch[:, 1:]

        return x.to(device), y.to(device)
