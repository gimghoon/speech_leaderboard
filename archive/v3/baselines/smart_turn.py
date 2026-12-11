"""G1: Smart Turn v3.x (pipecat-ai, BSD-2), used as-is with no Korean fine-tuning.

Reimplements pipecat-ai/smart-turn inference.py: last 8 s of 16 kHz audio,
left-padded with zeros, WhisperFeatureExtractor(chunk_length=8) features,
ONNX model outputs a sigmoid probability that the turn is complete.

    pip install onnxruntime transformers huggingface_hub
    python -m evaluator.run --detector baselines/smart_turn.py:SmartTurn \
        --kwargs '{"variant": "v3.2-cpu"}' ...
"""
from __future__ import annotations

import numpy as np

from evaluator.api import SAMPLE_RATE, Detector

WINDOW_S = 8


class SmartTurn(Detector):
    max_audio_sec = WINDOW_S

    def __init__(self, variant: str = "v3.2-cpu", onnx_path: str | None = None, threads: int = 1):
        import onnxruntime as ort
        from transformers import WhisperFeatureExtractor

        if onnx_path is None:
            from huggingface_hub import hf_hub_download
            onnx_path = hf_hub_download("pipecat-ai/smart-turn-v3", f"smart-turn-{variant}.onnx")
        so = ort.SessionOptions()
        so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        so.inter_op_num_threads = 1
        so.intra_op_num_threads = threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(onnx_path, sess_options=so)
        self.fe = WhisperFeatureExtractor(chunk_length=WINDOW_S)
        self.name = f"Smart Turn {variant} (G1)"

    def predict(self, audio, t, silence_dur):
        n = WINDOW_S * SAMPLE_RATE
        x = np.asarray(audio, dtype=np.float32)[-n:]
        if len(x) < n:
            x = np.pad(x, (n - len(x), 0))
        feats = self.fe(x, sampling_rate=SAMPLE_RATE, return_tensors="np", padding="max_length",
                        max_length=n, truncation=True, do_normalize=True).input_features
        out = self.session.run(None, {"input_features": feats.astype(np.float32)})
        return float(np.asarray(out[0]).reshape(-1)[0])
