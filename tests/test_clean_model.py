from __future__ import annotations

import hashlib
from pathlib import Path

from basisllm.generate import generate_answer, load_checkpoint
from basisllm.model import count_parameters

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models" / "clean_mini"


def test_clean_public_model_files_and_load():
    ckpt = MODEL_DIR / "best.pt"
    tok = MODEL_DIR / "tokenizer.json"
    assert ckpt.exists() and tok.exists()
    assert hashlib.sha256(ckpt.read_bytes()).hexdigest() == "cec71ebbdda5c31fe1c54740f7fca06d263b4cf3a8dab0e07139ed090fe6b413"
    model, tokenizer, meta = load_checkpoint(ckpt, device="cpu")
    assert count_parameters(model) == 5_344_512
    assert tokenizer.vocab_size == 2048
    assert float(meta["val_loss"]) < 1.5
    out = generate_answer(
        model, tokenizer, "SM59 RFC connection test fails after a password change",
        max_new_tokens=6, temperature=0.0, top_k=0, top_p=1.0, seed=1, device="cpu",
    )
    assert isinstance(out, str)
