"""Random training batches from a prepared token file."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch


class Batches:
    """Random training windows from a token file.

    Each example is block_size consecutive tokens x, and the same window
    shifted by one, y: the model learns to predict y[t] from x[0..t].
    """

    def __init__(self, path: Path, block_size: int, batch_size: int, device: str):
        # memmap: the file is read lazily, so datasets larger than RAM work.
        self.data = np.memmap(path, dtype=np.uint16, mode="r")
        self.block_size = block_size
        self.batch_size = batch_size
        self.device = device
        if len(self.data) <= block_size + 1:
            raise ValueError(f"{path} has only {len(self.data)} tokens")

    def __len__(self) -> int:
        return len(self.data)

    def get(self) -> tuple[torch.Tensor, torch.Tensor]:
        starts = np.random.randint(0, len(self.data) - self.block_size - 1, size=self.batch_size)
        x = np.stack([self.data[s:s + self.block_size] for s in starts]).astype(np.int64)
        y = np.stack([self.data[s + 1:s + 1 + self.block_size] for s in starts]).astype(np.int64)
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if self.device.startswith("cuda"):
            # Pinned memory lets the copy to the GPU overlap with computation.
            return (x.pin_memory().to(self.device, non_blocking=True),
                    y.pin_memory().to(self.device, non_blocking=True))
        return x.to(self.device), y.to(self.device)
