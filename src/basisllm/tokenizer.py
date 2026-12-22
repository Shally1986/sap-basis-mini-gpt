"""A byte-level BPE tokenizer implemented from scratch.

The implementation is intentionally small and dependency-free so the full language-model
pipeline (tokenizer, architecture, training loop, sampling) is transparent and reproducible.
"""

from __future__ import annotations

import heapq
import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

from .prompts import SPECIAL_TOKENS

# GPT-2 style pre-tokenisation pattern. It keeps leading spaces attached to words and
# splits numbers, punctuation and whitespace into manageable chunks.
PRETOKEN_RE = re.compile(
    r"""'s|'t|'re|'ve|'m|'ll|'d| ?[A-Za-z]+| ?[0-9]+| ?[^\sA-Za-z0-9]+|\s+(?!\S)|\s+"""
)
SPECIAL_SPLIT_RE = re.compile("(" + "|".join(re.escape(t) for t in SPECIAL_TOKENS) + ")")


def bytes_to_unicode() -> dict[int, str]:
    """Reversible byte-to-printable-unicode mapping (same idea as GPT-2's encoder)."""
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs], strict=True))


BYTE_ENCODER = bytes_to_unicode()
BYTE_DECODER = {v: k for k, v in BYTE_ENCODER.items()}


def pretokenize(text: str) -> list[str]:
    return PRETOKEN_RE.findall(text)


def get_pair_counts(
    words: list[list[str]],
    freqs: list[int],
) -> tuple[Counter[tuple[str, str]], dict[tuple[str, str], set[int]]]:
    pair_counts: Counter[tuple[str, str]] = Counter()
    pair_to_words: dict[tuple[str, str], set[int]] = defaultdict(set)
    for wi, word in enumerate(words):
        if len(word) < 2:
            continue
        f = freqs[wi]
        for a, b in zip(word, word[1:]):
            pair = (a, b)
            pair_counts[pair] += f
            pair_to_words[pair].add(wi)
    return pair_counts, pair_to_words


def merge_word(word: list[str], pair: tuple[str, str], merged: str) -> list[str]:
    a, b = pair
    out: list[str] = []
    i = 0
    n = len(word)
    while i < n:
        if i < n - 1 and word[i] == a and word[i + 1] == b:
            out.append(merged)
            i += 2
        else:
            out.append(word[i])
            i += 1
    return out


def train_bpe(
    texts: Iterable[str],
    vocab_size: int = 2048,
    max_chars: int | None = None,
) -> dict:
    """Train byte-level BPE merges on a corpus and return a serialisable tokenizer dict.

    ``vocab_size`` includes special tokens, the 256 byte tokens and learned merges.
    """
    num_specials = len(SPECIAL_TOKENS)
    if vocab_size < num_specials + 256:
        raise ValueError(f"vocab_size must be at least {num_specials + 256}")

    chunk_counts: Counter[str] = Counter()
    used_chars = 0
    for text in texts:
        if not text:
            continue
        if max_chars is not None and used_chars >= max_chars:
            break
        if max_chars is not None:
            text = text[: max_chars - used_chars]
        used_chars += len(text)
        for chunk in pretokenize(text):
            chunk_counts[chunk] += 1

    words: list[list[str]] = []
    freqs: list[int] = []
    for chunk, freq in chunk_counts.items():
        chars = [BYTE_ENCODER[b] for b in chunk.encode("utf-8")]
        if len(chars) >= 2:
            words.append(chars)
            freqs.append(freq)

    pair_counts, pair_to_words = get_pair_counts(words, freqs)
    heap: list[tuple[int, tuple[str, str]]] = [(-c, p) for p, c in pair_counts.items() if c > 0]
    heapq.heapify(heap)

    merges: list[tuple[str, str]] = []
    num_merges = vocab_size - num_specials - 256
    for _ in range(num_merges):
        best_pair: tuple[str, str] | None = None
        while heap:
            neg_count, pair = heapq.heappop(heap)
            if pair_counts.get(pair, 0) == -neg_count and neg_count < 0:
                best_pair = pair
                break
        if best_pair is None:
            break
        a, b = best_pair
        merged = a + b
        merges.append(best_pair)

        affected = list(pair_to_words.pop(best_pair, set()))
        # Drop the merged pair from the global count and recompute affected word pairs.
        pair_counts.pop(best_pair, None)
        touched_pairs: set[tuple[str, str]] = set()
        for wi in affected:
            old_word = words[wi]
            f = freqs[wi]
            # Remove counts contributed by the old word.
            for x, y in zip(old_word, old_word[1:]):
                p = (x, y)
                pair_counts[p] -= f
                touched_pairs.add(p)
            new_word = merge_word(old_word, best_pair, merged)
            words[wi] = new_word
            # Add counts from the new word and register inverted indices.
            for x, y in zip(new_word, new_word[1:]):
                p = (x, y)
                pair_counts[p] += f
                touched_pairs.add(p)
                pair_to_words[p].add(wi)

        # Remove empty/stale inverted-index entries for touched pairs, then rebuild heap entries.
        for p in touched_pairs:
            if pair_counts.get(p, 0) <= 0:
                pair_counts.pop(p, None)
                pair_to_words.pop(p, None)
            else:
                heapq.heappush(heap, (-pair_counts[p], p))

    base_tokens = [BYTE_ENCODER[b] for b in range(256)]
    vocab: dict[str, int] = {}
    for i, tok in enumerate(SPECIAL_TOKENS):
        vocab[tok] = i
    next_id = num_specials
    for tok in base_tokens:
        vocab[tok] = next_id
        next_id += 1
    for a, b in merges:
        tok = a + b
        if tok not in vocab:
            vocab[tok] = next_id
            next_id += 1

    return {
        "version": 1,
        "special_tokens": list(SPECIAL_TOKENS),
        "vocab": vocab,
        "merges": [[a, b] for a, b in merges],
    }


class ByteBPETokenizer:
    """Encoder/decoder for the from-scratch byte-level BPE tokenizer."""

    def __init__(self, vocab: dict[str, int], merges: list[list[str]], special_tokens: list[str] | None = None):
        self.vocab = dict(vocab)
        self.id_to_token = {i: t for t, i in self.vocab.items()}
        self.merges = [tuple(m) for m in merges]
        self.special_tokens = list(special_tokens or SPECIAL_TOKENS)
        self.special_to_id = {t: self.vocab[t] for t in self.special_tokens}
        self.id_to_special = {i: t for t, i in self.special_to_id.items()}
        self.bpe_ranks = {pair: i for i, pair in enumerate(self.merges)}
        self._cache: dict[str, tuple[int, ...]] = {}
        self.pad_id = self.special_to_id.get("<|pad|>", 0)
        self.end_id = self.special_to_id.get("<|end|>", 4)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    @classmethod
    def from_file(cls, path: str | Path) -> ByteBPETokenizer:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        return cls(data["vocab"], data["merges"], data.get("special_tokens", SPECIAL_TOKENS))

    def to_dict(self) -> dict:
        return {
            "version": 1,
            "special_tokens": self.special_tokens,
            "vocab": self.vocab,
            "merges": [list(m) for m in self.merges],
        }

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, ensure_ascii=False)
            f.write("\n")

    def _bpe(self, chunk: str) -> tuple[int, ...]:
        cached = self._cache.get(chunk)
        if cached is not None:
            return cached
        word = [BYTE_ENCODER[b] for b in chunk.encode("utf-8")]
        if len(word) > 1:
            while True:
                best_pair = None
                best_rank = None
                for i in range(len(word) - 1):
                    pair = (word[i], word[i + 1])
                    rank = self.bpe_ranks.get(pair)
                    if rank is not None and (best_rank is None or rank < best_rank):
                        best_rank = rank
                        best_pair = pair
                if best_pair is None:
                    break
                first, second = best_pair
                merged = first + second
                out: list[str] = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == first and word[i + 1] == second:
                        out.append(merged)
                        i += 2
                    else:
                        out.append(word[i])
                        i += 1
                word = out
        ids = tuple(self.vocab[w] for w in word)
        self._cache[chunk] = ids
        return ids

    def encode(self, text: str, allow_special: bool = True) -> list[int]:
        """Encode text into token IDs. Special tokens are recognised as atomic tokens."""
        if not text:
            return []
        ids: list[int] = []
        parts = SPECIAL_SPLIT_RE.split(text) if allow_special else [text]
        special_set = set(self.special_tokens) if allow_special else set()
        for part in parts:
            if not part:
                continue
            if part in special_set:
                ids.append(self.special_to_id[part])
                continue
            for chunk in pretokenize(part):
                ids.extend(self._bpe(chunk))
        return ids

    def decode(self, ids: Iterable[int], skip_special: bool = True) -> str:
        """Decode token IDs back into text."""
        pieces: list[str] = []
        for idx in ids:
            idx = int(idx)
            if idx in self.id_to_special:
                if not skip_special:
                    pieces.append(self.id_to_special[idx])
                continue
            tok = self.id_to_token.get(idx)
            if tok is None:
                continue
            pieces.append(tok)
        raw = bytearray()
        for piece in pieces:
            for ch in piece:
                b = BYTE_DECODER.get(ch)
                if b is None:
                    raw.extend(ch.encode("utf-8"))
                else:
                    raw.append(b)
        return raw.decode("utf-8", errors="replace")

    def token_bytes(self, idx: int) -> bytes:
        tok = self.id_to_token[int(idx)]
        return bytes(BYTE_DECODER[ch] for ch in tok if ch in BYTE_DECODER)
