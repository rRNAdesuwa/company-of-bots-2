"""Import before numerical libraries in every Phase 3 entry point."""
import os

for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[name] = "4"
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"

import torch

torch.set_num_threads(4)
if torch.get_num_interop_threads() != 1:
    torch.set_num_interop_threads(1)
