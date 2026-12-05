"""Compact domain tokenizers for SMS Pocket Parser research.

- ByteTokenizer (260 tokens): Zero OOV, exact 1:1 UTF-8 byte offsets, zero fragmentation of Indian UPI IDs/amounts,
  and >99% smaller embedding table than a 65k general LLM vocab.
- CompactBPETokenizer (512-4096 tokens): Fast word-frequency-weighted byte-level BPE (~50-100x faster than raw scans)
  with exact byte offsets for 1-pass extractive span alignment.
"""
from collections import Counter
import json
from pathlib import Path
import re

PAD_ID, BOS_ID, EOS_ID, SEP_ID = 0, 1, 2, 3
SPECIAL_COUNT = 4
_PRETOK_RE = re.compile(r"\s+|[A-Za-z]+|[0-9]+|[^\sA-Za-z0-9]+")


class ByteTokenizer:
    kind = "byte"

    def __init__(self):
        self.pad_id = PAD_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID
        self.sep_id = SEP_ID
        self.vocab_size = SPECIAL_COUNT + 256

    def encode(self, text: str) -> list[int]:
        return [SPECIAL_COUNT + b for b in text.encode("utf-8", errors="replace")]

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        raw = text.encode("utf-8", errors="replace")
        ids = [SPECIAL_COUNT + b for b in raw]
        offsets = [(i, i + 1) for i in range(len(raw))]
        return ids, offsets

    def decode(self, ids: list[int]) -> str:
        raw = bytes(i - SPECIAL_COUNT for i in ids if SPECIAL_COUNT <= i < self.vocab_size)
        return raw.decode("utf-8", errors="replace")

    def encode_prompt(self, sms_body: str) -> list[int]:
        return [self.bos_id] + self.encode(sms_body[:600]) + [self.sep_id]

    def encode_target(self, target_str: str) -> list[int]:
        return self.encode(target_str) + [self.eos_id]

    def save(self, path: str | Path):
        Path(path).write_text(json.dumps({"kind": "byte", "vocab_size": self.vocab_size}, indent=2), encoding="utf-8")


class CompactBPETokenizer:
    """Fast word-frequency-weighted byte-level BPE tokenizer trained on domain SMS + JSON text."""
    kind = "bpe"

    def __init__(self, merges: list[tuple[int, int]] | None = None):
        self.pad_id = PAD_ID
        self.bos_id = BOS_ID
        self.eos_id = EOS_ID
        self.sep_id = SEP_ID
        self.merges: list[tuple[int, int]] = merges or []
        self._build_tables()

    def _build_tables(self):
        self.vocab_size = SPECIAL_COUNT + 256 + len(self.merges)
        self.merge_map = {pair: SPECIAL_COUNT + 256 + i for i, pair in enumerate(self.merges)}
        self.id_to_bytes: dict[int, bytes] = {SPECIAL_COUNT + b: bytes([b]) for b in range(256)}
        for i, (a, b) in enumerate(self.merges):
            self.id_to_bytes[SPECIAL_COUNT + 256 + i] = self.id_to_bytes[a] + self.id_to_bytes[b]
        self._chunk_cache: dict[str, list[int]] = {}

    @classmethod
    def train(cls, texts: list[str], vocab_size: int = 1024) -> "CompactBPETokenizer":
        """Train BPE over pre-tokenized unique word chunks weighted by frequency (fast pure Python)."""
        num_merges = max(0, vocab_size - (SPECIAL_COUNT + 256))
        chunk_freqs: Counter[tuple[int, ...]] = Counter()
        for t in texts:
            for ch in _PRETOK_RE.findall(t):
                raw = tuple(SPECIAL_COUNT + b for b in ch.encode("utf-8", errors="replace"))
                if raw:
                    chunk_freqs[raw] += 1

        words: list[list[int]] = [list(w) for w in chunk_freqs]
        freqs: list[int] = list(chunk_freqs.values())
        merges: list[tuple[int, int]] = []

        for i in range(num_merges):
            pair_counts: Counter[tuple[int, int]] = Counter()
            for w, f in zip(words, freqs):
                if len(w) < 2:
                    continue
                for a, b in zip(w, w[1:]):
                    pair_counts[(a, b)] += f
            if not pair_counts:
                break
            best, freq = pair_counts.most_common(1)[0]
            if freq < 2:
                break
            new_id = SPECIAL_COUNT + 256 + i
            merges.append(best)
            a_b, b_b = best
            for wi, w in enumerate(words):
                if len(w) < 2 or a_b not in w:
                    continue
                out = []
                j, n = 0, len(w)
                while j < n:
                    if j + 1 < n and w[j] == a_b and w[j + 1] == b_b:
                        out.append(new_id)
                        j += 2
                    else:
                        out.append(w[j])
                        j += 1
                words[wi] = out
        return cls(merges)

    def _encode_chunk(self, chunk: str) -> list[int]:
        cached = self._chunk_cache.get(chunk)
        if cached is not None:
            return cached
        ids = [SPECIAL_COUNT + b for b in chunk.encode("utf-8", errors="replace")]
        while len(ids) >= 2:
            best_rank = None
            best_pair = None
            for a, b in zip(ids, ids[1:]):
                r = self.merge_map.get((a, b))
                if r is not None and (best_rank is None or r < best_rank):
                    best_rank = r
                    best_pair = (a, b)
            if best_pair is None:
                break
            a_b, b_b = best_pair
            out, j, n = [], 0, len(ids)
            while j < n:
                if j + 1 < n and ids[j] == a_b and ids[j + 1] == b_b:
                    out.append(best_rank)
                    j += 2
                else:
                    out.append(ids[j])
                    j += 1
            ids = out
        if len(self._chunk_cache) < 32768:
            self._chunk_cache[chunk] = ids
        return ids

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        for ch in _PRETOK_RE.findall(text):
            out.extend(self._encode_chunk(ch))
        return out

    def encode_with_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        ids = self.encode(text)
        offsets: list[tuple[int, int]] = []
        pos = 0
        for tid in ids:
            blen = len(self.id_to_bytes[tid])
            offsets.append((pos, pos + blen))
            pos += blen
        return ids, offsets

    def decode(self, ids: list[int]) -> str:
        buf = b"".join(self.id_to_bytes[i] for i in ids if i in self.id_to_bytes)
        return buf.decode("utf-8", errors="replace")

    def encode_prompt(self, sms_body: str) -> list[int]:
        return [self.bos_id] + self.encode(sms_body[:600]) + [self.sep_id]

    def encode_target(self, target_str: str) -> list[int]:
        return self.encode(target_str) + [self.eos_id]

    def save(self, path: str | Path):
        Path(path).write_text(
            json.dumps({"kind": "bpe", "vocab_size": self.vocab_size, "merges": self.merges}),
            encoding="utf-8",
        )


def load_tokenizer(path: str | Path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data["kind"] == "byte":
        return ByteTokenizer()
    if data["kind"] == "bpe":
        return CompactBPETokenizer([tuple(p) for p in data["merges"]])
    raise ValueError(f"Unknown tokenizer kind: {data['kind']}")
