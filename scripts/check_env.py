#!/usr/bin/env python
"""Check the Kaggle hardware envelope (T4/P100 safe: FP16 + SDPA, no BF16/FA2)."""
import torch

print("PyTorch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available(), "| Device count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  GPU {i}: {p.name} | VRAM: {p.total_memory/1e9:.2f} GB | CC: {p.major}.{p.minor}")
    if (p.major, p.minor) in [(7, 5), (6, 0)]:
        print("    -> T4/P100 detected: use float16 + sdpa (no BF16 / FlashAttention-2).")
print("OK: environment check complete.")
