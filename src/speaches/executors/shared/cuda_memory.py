from collections.abc import Generator
from contextlib import contextmanager

import torch


@contextmanager
def release_cuda_cache() -> Generator[None]:
    """Give the GPU memory PyTorch cached during the block back to the device.

    PyTorch keeps freed GPU memory for reuse by the same process. With several uvicorn workers on one GPU each worker
    holds on to the peak of its largest request, and together they fill the card. No-op when CUDA isn't in use.
    """
    try:
        yield
    finally:
        torch.cuda.empty_cache()
