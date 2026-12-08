"""K1: Smart Turn v3.2 fine-tuned on Train-auto (k1/train.py), checkpoint chosen on Ext-dev.

Same inference path as G1 (baselines/smart_turn.py); only the ONNX weights differ.

    python -m evaluator.run --detector baselines/k1_smart_turn.py:K1 --kwargs '{"onnx_path": "runs/k1/k1.onnx"}' ...
"""
from __future__ import annotations

from smart_turn import SmartTurn


class K1(SmartTurn):
    def __init__(self, onnx_path: str = "runs/k1/k1.onnx", threads: int = 1, name: str = "Smart Turn K1 (K1)"):
        super().__init__(onnx_path=onnx_path, threads=threads)
        self.name = name
