"""
text_encoder.py
────────────────────────────────────────────
  Encode a text query into a 512-d embedding using ONNX Runtime.

  Takes "dog on a beach" → returns a vector in the same space
  as image embeddings from the vision encoder.

  Usage:
      from text_encoder import TextEncoder
      enc = TextEncoder()
      emb = enc.encode("dog on a beach")  # → shape (512,)
──────────────────────────────────────────────────────────────────
"""

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer


_DEFAULT_TEXT_MODEL = Path("models/clip_text_int8.onnx")
_DEFAULT_TOKENIZER = Path("models/tokenizer/tokenizer.json")
_MAX_LENGTH = 77  # CLIP's max sequence length


class TextEncoder:
    """
    Lightweight text encoder using ONNX Runtime + tokenizers.
    No PyTorch or transformers dependency needed.
    """

    def __init__(
        self,
        model_path: str = str(_DEFAULT_TEXT_MODEL),
        tokenizer_path: str = str(_DEFAULT_TOKENIZER),
    ):
        # Validate paths
        for name, p in [("Model", model_path), ("Tokenizer", tokenizer_path)]:
            if not Path(p).is_file():
                raise FileNotFoundError(f"{name} not found: {p}")

        self.session = ort.InferenceSession(
            model_path, providers=["CPUExecutionProvider"]
        )
        self.tokenizer = Tokenizer.from_file(tokenizer_path)

        # CLIP special token IDs
        self.bos_id = 49406  # start of text
        self.eos_id = 49407  # end of text
        self.pad_id = 0

    def tokenize(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        """
        Tokenize text → (input_ids, attention_mask).

        CLIP expects:
        - Padded/truncated to exactly 77 tokens
        - [BOS] ... tokens ... [EOS] [PAD] [PAD] ...
        """
        encoded = self.tokenizer.encode(text)

        # CLIP format: [BOS] tokens [EOS] ...pad to 77...
        tokens = [self.bos_id] + encoded.ids[: _MAX_LENGTH - 2] + [self.eos_id]

        # Pad to max_length
        padding = _MAX_LENGTH - len(tokens)
        if padding > 0:
            tokens = tokens + [self.pad_id] * padding
        else:
            tokens = tokens[:_MAX_LENGTH]

        input_ids = np.array([tokens], dtype=np.int32)
        attention_mask = np.ones((1, _MAX_LENGTH), dtype=np.int32)
        # Zero out padding positions in attention mask
        if padding > 0:
            attention_mask[0, -padding:] = 0

        return input_ids, attention_mask

    def encode(self, text: str) -> np.ndarray:
        """Encode text → 512-d L2-normalized embedding."""
        input_ids, attention_mask = self.tokenize(text)

        outputs = self.session.run(
            None,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            },
        )
        return outputs[0].squeeze(0)  # (512,)


# ── Quick test ──────────────────────────────────────────────────

if __name__ == "__main__":
    enc = TextEncoder()
    emb = enc.encode("dog on a beach")
    print(f"Query: dog on a beach")
    print(f"Embedding: shape={emb.shape}, norm={np.linalg.norm(emb):.6f}")
    print(f"First 5: {emb[:5].tolist()}")

    emb2 = enc.encode("a different query")
    sim = float(emb @ emb2 / (np.linalg.norm(emb) * np.linalg.norm(emb2)))
    print(f"Similarity to different query: {sim:.4f}")