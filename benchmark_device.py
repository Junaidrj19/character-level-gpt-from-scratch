import torch
import platform

print("Python platform:", platform.platform())
print("PyTorch version:", torch.__version__)

print("MPS built:", torch.backends.mps.is_built())
print("MPS available:", torch.backends.mps.is_available())

if torch.backends.mps.is_available():
    print("Apple M4 GPU is available through MPS.")
else:
    print("MPS unavailable. Check your PyTorch installation.")

