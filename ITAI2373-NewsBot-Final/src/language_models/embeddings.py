"""Local inference with the pretrained, quantized all-MiniLM-L6-v2 transformer."""

import numpy as np
import onnxruntime as ort
from config.settings import MODELS
from tokenizers import Tokenizer


class Encoder:
    """Mean-pool token embeddings with the attention mask and L2-normalize rows."""

    def __init__(self):
        self.tokenizer = Tokenizer.from_file(str(MODELS / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=256)
        self.tokenizer.enable_padding(pad_id=0, pad_token="[PAD]")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(MODELS / "minilm.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def encode(self, texts):
        """Return one 384-dimensional vector per input string."""
        if not texts:
            return np.empty((0, 384), dtype=np.float32)
        enc = self.tokenizer.encode_batch(texts)
        arrays = {
            name: np.array([getattr(e, attr) for e in enc], dtype=np.int64)
            for name, attr in [
                ("input_ids", "ids"),
                ("token_type_ids", "type_ids"),
                ("attention_mask", "attention_mask"),
            ]
        }
        inputs = {i.name: arrays[i.name] for i in self.session.get_inputs()}
        hidden = self.session.run(None, inputs)[0]
        mask = arrays["attention_mask"][:, :, None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1).clip(1)
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
