"""Deterministic, lossless byte-level BPE with reserved controller tokens.

Model training never imports third-party tokenizers. The ordinary text API encodes
literal controller-looking strings as bytes, not as privileged delimiters.
"""
from __future__ import annotations
from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

SPECIAL_TOKENS = (
    "<|AXIOM|>", "<|CONTEXT|>", "<|DERIVE|>", "<|END|>", "<|PAD|>",
    "<|DOC|>", "<|PARA|>", "<|EQUATION|>", "<|TERMS|>", "<|CONSEQUENCE|>",
)


@dataclass
class ByteBPE:
    merges: list[tuple[int, int]]
    special_tokens: tuple[str, ...] = SPECIAL_TOKENS
    _cache_len: int = field(default=-1, init=False, repr=False, compare=False)
    _merge_rank: dict[tuple[int, int], int] = field(default_factory=dict, init=False, repr=False, compare=False)
    _expanded_cache: list[bytes] = field(default_factory=list, init=False, repr=False, compare=False)
    _special_index: dict[str, int] = field(default_factory=dict, init=False, repr=False, compare=False)

    def _ensure_caches(self) -> None:
        if self._cache_len == len(self.merges) and self._expanded_cache:
            return
        expanded = [bytes([i]) for i in range(256)]
        ranks: dict[tuple[int, int], int] = {}
        for idx, (a, b) in enumerate(self.merges):
            if not (0 <= a < len(expanded) and 0 <= b < len(expanded)):
                raise ValueError("Invalid BPE merge table")
            new_id = 256 + idx
            expanded.append(expanded[a] + expanded[b])
            if (a, b) not in ranks:
                ranks[(a, b)] = new_id
        base = 256 + len(self.merges)
        self._expanded_cache = expanded
        self._merge_rank = ranks
        self._special_index = {tok: base + i for i, tok in enumerate(self.special_tokens)}
        self._cache_len = len(self.merges)

    @property
    def base_vocab_size(self) -> int:
        return 256 + len(self.merges)

    @property
    def vocab_size(self) -> int:
        return self.base_vocab_size + len(self.special_tokens)

    def special_id(self, name: str) -> int:
        self._ensure_caches()
        try:
            return self._special_index[name]
        except KeyError as exc:
            raise ValueError(f"{name!r} is not in special_tokens") from exc

    @staticmethod
    def _replace(seq: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
        a, b = pair
        out: list[int] = []
        append = out.append
        i = 0
        n = len(seq)
        while i < n:
            if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                append(new_id)
                i += 2
            else:
                append(seq[i])
                i += 1
        return out

    @classmethod
    def train(cls, texts: list[str], target_base_vocab_size: int = 8192,
              min_pair_frequency: int = 2) -> "ByteBPE":
        if target_base_vocab_size < 256:
            raise ValueError("Target vocabulary must include all 256 bytes")
        if min_pair_frequency < 1:
            raise ValueError("Minimum pair frequency must be positive")
        grouped: dict[bytes, int] = {}
        for text in texts:
            raw = text.encode("utf-8")
            grouped[raw] = grouped.get(raw, 0) + 1
        sequences = [list(raw) for raw in grouped]
        weights = list(grouped.values())
        all_unit = all(w == 1 for w in weights)
        merges: list[tuple[int, int]] = []
        replace = cls._replace
        while 256 + len(merges) < target_base_vocab_size:
            counts: Counter[tuple[int, int]] = Counter()
            if all_unit:
                for seq in sequences:
                    counts.update(zip(seq, seq[1:]))
            else:
                for seq, w in zip(sequences, weights):
                    local = Counter(zip(seq, seq[1:]))
                    for pair, cnt in local.items():
                        counts[pair] += cnt * w
            best_pair: tuple[int, int] | None = None
            best_count = min_pair_frequency - 1
            for pair, cnt in counts.items():
                if cnt > best_count or (cnt == best_count and best_pair is not None and pair < best_pair):
                    best_count = cnt
                    best_pair = pair
            if best_pair is None or best_count < min_pair_frequency:
                break
            new_id = 256 + len(merges)
            sequences = [replace(seq, best_pair, new_id) for seq in sequences]
            merges.append(best_pair)
        return cls(merges)

    def encode(self, text: str) -> list[int]:
        seq = list(text.encode("utf-8"))
        if len(seq) < 2 or not self.merges:
            return seq
        self._ensure_caches()
        ranks = self._merge_rank
        get_rank = ranks.get
        # Skipping merges absent from `seq` is mathematically identical to iterating
        # through all merges in training order: any earlier merge not present is a no-op.
        while len(seq) >= 2:
            best_id = 1 << 60
            best_pair: tuple[int, int] | None = None
            prev = seq[0]
            for i in range(1, len(seq)):
                cur = seq[i]
                pair = (prev, cur)
                r = get_rank(pair)
                if r is not None and r < best_id:
                    best_id = r
                    best_pair = pair
                prev = cur
            if best_pair is None:
                break
            seq = self._replace(seq, best_pair, best_id)
        return seq

    def _expansions(self) -> list[bytes]:
        self._ensure_caches()
        return self._expanded_cache

    def token_bytes(self, ids: list[int], *, allow_special: bool = False) -> bytes:
        expanded = self._expansions()
        base = len(expanded)
        vocab = self.vocab_size
        parts: list[bytes] = []
        append = parts.append
        for token in ids:
            if 0 <= token < base:
                append(expanded[token])
            elif allow_special and base <= token < vocab:
                append(self.special_tokens[token - base].encode("utf-8"))
            else:
                raise ValueError(f"Invalid or privileged token in ordinary decode: {token}")
        return b"".join(parts)

    def decode(self, ids: list[int], *, allow_special: bool = False, errors: str = "strict") -> str:
        return self.token_bytes(ids, allow_special=allow_special).decode("utf-8", errors=errors)

    def encode_structured(self, sections: list[tuple[str, str]]) -> list[int]:
        """Only controller code can request special tokens via explicit sections."""
        output: list[int] = []
        for name, text in sections:
            output.append(self.special_id(name))
            output.extend(self.encode(text))
        return output

    def as_dict(self) -> dict:
        return {"format": 1, "merges": [list(x) for x in self.merges],
                "special_tokens": list(self.special_tokens)}

    def digest(self) -> str:
        data = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(data.encode("utf-8")).hexdigest()

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.as_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "ByteBPE":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        if raw["format"] != 1:
            raise ValueError("Unsupported tokenizer format")
        if tuple(raw["special_tokens"]) != SPECIAL_TOKENS:
            raise ValueError("Special token assignments do not match protocol")
        instance = cls([tuple(pair) for pair in raw["merges"]])
        instance._expansions()
        return instance
