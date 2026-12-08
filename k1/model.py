"""Smart Turn v3 model in PyTorch, initialised from the released ONNX weights.

The architecture follows pipecat-ai/smart-turn train.py (BSD-2): Whisper Tiny
encoder (400 positions = 8 s), attention pooling, small MLP head, sigmoid output.
Only ONNX files are published, so `from_onnx` copies the ONNX initializers into
this module (MatMul weights are stored transposed and unnamed in the export; they
are matched through the bias Add that follows them, k_proj by position).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
from transformers import WhisperConfig
from transformers.models.whisper.modeling_whisper import WhisperEncoder


def whisper_tiny_config() -> WhisperConfig:
    cfg = WhisperConfig(d_model=384, encoder_layers=4, encoder_attention_heads=6, encoder_ffn_dim=1536,
                        num_mel_bins=80, max_source_positions=400)
    return cfg


class SmartTurnV3(nn.Module):
    def __init__(self, config: WhisperConfig | None = None):
        super().__init__()
        config = config or whisper_tiny_config()
        config.max_source_positions = 400
        self.encoder = WhisperEncoder(config)
        h = config.d_model
        self.pool_attention = nn.Sequential(nn.Linear(h, 256), nn.Tanh(), nn.Linear(256, 1))
        self.classifier = nn.Sequential(nn.Linear(h, 256), nn.LayerNorm(256), nn.GELU(), nn.Dropout(0.1),
                                        nn.Linear(256, 64), nn.GELU(), nn.Linear(64, 1))

    def forward(self, input_features: torch.Tensor) -> torch.Tensor:
        """input_features [B, 80, 800] -> logits [B]"""
        hs = self.encoder(input_features=input_features).last_hidden_state
        w = torch.softmax(self.pool_attention(hs), dim=1)
        return self.classifier((hs * w).sum(1)).squeeze(-1)

    @classmethod
    def from_onnx(cls, path: str) -> "SmartTurnV3":
        import onnx
        from onnx import numpy_helper

        g = onnx.load(path).graph
        arrays = {i.name: numpy_helper.to_array(i) for i in g.initializer}
        consumers: dict[str, list] = {}
        for n in g.node:
            for x in n.input:
                consumers.setdefault(x, []).append(n)
        state = {k[len("inner."):]: v for k, v in arrays.items() if k.startswith("inner.")}
        pending_k = None
        for n in g.node:
            if n.op_type != "MatMul":
                continue
            w = [x for x in n.input if x in arrays and not x.startswith("inner.")]
            if not w:
                continue
            bias = [x for c in consumers.get(n.output[0], []) for x in c.input if x.startswith("inner.")]
            if bias:
                name = bias[0][len("inner."):-len(".bias")]
                state[name + ".weight"] = arrays[w[0]].T
                if name.endswith("q_proj"):
                    pending_k = name.replace("q_proj", "k_proj")
            else:  # k_proj has no bias and comes right after q_proj
                assert pending_k, f"unmatched MatMul {w[0]}"
                state[pending_k + ".weight"] = arrays[w[0]].T
                pending_k = None
        model = cls()
        missing, unexpected = model.load_state_dict({k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in state.items()},
                                                    strict=False)
        missing = [m for m in missing if not m.endswith("embed_positions.weight") or m not in state]
        if missing or unexpected:
            raise RuntimeError(f"weight mapping failed: missing={missing} unexpected={unexpected}")
        return model
