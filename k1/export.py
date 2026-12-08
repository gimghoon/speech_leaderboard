"""Export a K1 training checkpoint (state_dict .pt) to the ONNX file baselines/k1_smart_turn.py loads.

    python -m k1.export runs/k1_d05/ckpt_2082.pt runs/k1_d05/k1_last.onnx
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch

from .model import SmartTurnV3
from .train import export_onnx


def main() -> None:
    ckpt, out = Path(sys.argv[1]), Path(sys.argv[2])
    model = SmartTurnV3()
    model.load_state_dict(torch.load(ckpt, map_location="cpu"))
    export_onnx(model, out)
    print(f"{ckpt} -> {out}")


if __name__ == "__main__":
    main()
