"""
Base implementation for byte-level BPE tokenizers.

Provides:
- Pair counting
- Pair merging
- Token rendering
- Vocabulary construction
- UTF-8 decoding
- JSON v2 model serialization
"""

import json
import unicodedata
from collections.abc import Mapping, Sequence
from itertools import pairwise
from pathlib import Path

TokenPair = tuple[int, int]
PairCounts = dict[TokenPair, int]


def _validate_token_id(value: object, name: str) -> int:
    """
    Validate a token ID and return it as an integer.
    """

    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}")

    if value < 0:
        raise ValueError(f"{name} cannot be negative: {value}")

    return value


def get_counts(tokens: Sequence[int], counts: PairCounts | None = None) -> PairCounts:
    """
    Count adjacent token pairs.

    An existing dictionary can be supplied to accumulate counts.
    """

    if counts is None:
        counts = {}

    for a, b in pairwise(tokens):
        pair = (a, b)
        counts[pair] = counts.get(pair, 0) + 1

    return counts


def merge(tokens: Sequence[int], pair: TokenPair, new_token: int) -> list[int]:
    """
    Replace occurrences of a pair with a new token ID.

    Merging is performed from left to right.
    Overlapping occurrences are not merged simultaneously.
    """

    if not isinstance(pair, tuple) or len(pair) != 2:
        raise TypeError("pair must be a tuple containing exactly two token IDs")

    p0 = _validate_token_id(pair[0], "First pair token")
    p1 = _validate_token_id(pair[1], "Second pair token")
    new_token = _validate_token_id(new_token, "New token ID")

    new_tokens = []
    i = 0
    n = len(tokens)

    while i < n:
        if i + 1 < n and tokens[i] == p0 and tokens[i + 1] == p1:
            new_tokens.append(new_token)
            i += 2

        else:
            new_tokens.append(tokens[i])
            i += 1

    return new_tokens


def replace_control_chars(s: str) -> str:
    """
    Replace Unicode control characters with readable escapes.
    """

    chars = []

    for ch in s:
        if ch == "\n":
            chars.append("\\n")

        elif ch == "\r":
            chars.append("\\r")

        elif ch == "\t":
            chars.append("\\t")

        elif unicodedata.category(ch)[0] == "C":
            code = ord(ch)

            if code <= 0xFFFF:
                chars.append(f"\\u{code:04x}")
            else:
                chars.append(f"\\U{code:08x}")

        else:
            chars.append(ch)

    return "".join(chars)


def render_token(token: bytes) -> str:
    """
    Convert token bytes into a human-readable representation.

    Invalid UTF-8 sequences are escaped instead of raising errors.
    """

    text = token.decode("utf-8", errors="backslashreplace")

    return replace_control_chars(text)


class BaseTokenizer:
    """
    Base class for byte-level BPE tokenizers.

    merges:
        (token_id_1, token_id_2) -> resulting_token_id

    pattern:
        Regex pattern used for pre-tokenization.

    special_tokens:
        Special token string -> token ID.

    vocab:
        Token ID -> bytes.
    """

    MODEL_FORMAT = "mybpe"
    MODEL_VERSION = 2

    def __init__(self):

        self.merges: dict[TokenPair, int] = {}
        self.pattern: str = ""
        self.special_tokens: dict[str, int] = {}

        self.vocab: dict[int, bytes] = self._build_vocab()

    def decode(self, tokens: Sequence[int]) -> str:
        """
        Convert token IDs back into text.

        All byte sequences are concatenated before UTF-8 decoding
        because individual BPE tokens may contain incomplete
        UTF-8 sequences.
        """

        byte_sequence = bytearray()

        for token_id in tokens:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(
                    f"Token ID must be an integer, got {type(token_id).__name__}"
                )

            if token_id not in self.vocab:
                raise ValueError(f"Unknown token ID: {token_id}")

            byte_sequence.extend(self.vocab[token_id])

        return byte_sequence.decode("utf-8", errors="replace")

    @staticmethod
    def _build_vocab_from(
        merges: Mapping[TokenPair, int], special_tokens: Mapping[str, int]
    ) -> dict[int, bytes]:
        """
        Reconstruct vocabulary deterministically from merges.
        """

        if not isinstance(merges, Mapping):
            raise TypeError("merges must be a mapping")

        if not isinstance(special_tokens, Mapping):
            raise TypeError("special_tokens must be a mapping")

        vocab = {token_id: bytes([token_id]) for token_id in range(256)}

        merge_outputs: dict[int, TokenPair] = {}

        for pair, raw_token_id in merges.items():
            if not isinstance(pair, tuple) or len(pair) != 2:
                raise TypeError(f"Invalid merge pair: {pair!r}")

            p0 = _validate_token_id(pair[0], "Left merge token")
            p1 = _validate_token_id(pair[1], "Right merge token")
            token_id = _validate_token_id(raw_token_id, "Merge token ID")

            if token_id < 256:
                raise ValueError(f"Merge token ID must be >= 256: {token_id}")

            if token_id in merge_outputs:
                raise ValueError(f"Duplicate merge token ID: {token_id}")

            merge_outputs[token_id] = (p0, p1)

        for token_id, (p0, p1) in sorted(merge_outputs.items()):
            if p0 not in vocab or p1 not in vocab:
                raise ValueError(
                    f"Merge for token {token_id} references "
                    f"undefined tokens: ({p0}, {p1})"
                )

            vocab[token_id] = vocab[p0] + vocab[p1]

        for special, raw_token_id in special_tokens.items():
            if not isinstance(special, str):
                raise TypeError("Special token must be a string")

            if not special:
                raise ValueError("Special token cannot be empty")

            token_id = _validate_token_id(raw_token_id, "Special token ID")

            if token_id < 256:
                raise ValueError(f"Special token ID must be >= 256: {token_id}")

            if token_id in vocab:
                raise ValueError(f"Duplicate token ID: {token_id}")

            vocab[token_id] = special.encode("utf-8")

        return vocab

    def _build_vocab(self) -> dict[int, bytes]:
        """
        Build vocabulary from current merges and special tokens.
        """

        return self._build_vocab_from(self.merges, self.special_tokens)

    def save(self, file_prefix: str | Path):
        """
        Save:
            file_prefix.model
            file_prefix.vocab

        The model uses JSON version 2.
        """

        file_prefix = str(file_prefix)

        model_file = Path(file_prefix + ".model")
        vocab_file = Path(file_prefix + ".vocab")

        model_file.parent.mkdir(parents=True, exist_ok=True)
        vocab_file.parent.mkdir(parents=True, exist_ok=True)

        vocab = self._build_vocab()
        self.vocab = vocab

        ordered_merges = sorted(self.merges.items(), key=lambda item: item[1])

        model_data = {
            "format": self.MODEL_FORMAT,
            "version": self.MODEL_VERSION,
            "pattern": self.pattern,
            "special_tokens": [
                {"token": special, "id": token_id}
                for special, token_id in self.special_tokens.items()
            ],
            "merges": [
                {"left": pair[0], "right": pair[1], "id": token_id}
                for pair, token_id in ordered_merges
            ],
        }

        with open(model_file, "w", encoding="utf-8") as f:
            json.dump(model_data, f, ensure_ascii=False, indent=2)

            f.write("\n")

        inverted_merges = {token_id: pair for pair, token_id in self.merges.items()}

        with open(vocab_file, "w", encoding="utf-8") as f:
            for token_id, token_bytes in sorted(vocab.items()):
                token_string = render_token(token_bytes)

                if token_id in inverted_merges:
                    tk0, tk1 = inverted_merges[token_id]

                    s0 = render_token(vocab[tk0])
                    s1 = render_token(vocab[tk1])

                    f.write(f"[{s0}][{s1}] -> [{token_string}] {token_id}\n")

                else:
                    f.write(f"[{token_string}] {token_id}\n")

        print(f"Model saved: {model_file}")
        print(f"Vocabulary saved: {vocab_file}")

    def load(self, model_file: str | Path):
        """
        Load a JSON v2 tokenizer model.
        """

        model_file = Path(model_file)

        if model_file.suffix != ".model":
            raise ValueError("Expected a .model file")

        if not model_file.is_file():
            raise FileNotFoundError(model_file)

        with open(model_file, "r", encoding="utf-8") as f:
            raw_data = f.read()

        pattern, merges, special_tokens = self._load_json_model(raw_data)

        vocab = self._build_vocab_from(merges, special_tokens)

        self.pattern = pattern
        self.merges = merges
        self.special_tokens = special_tokens
        self.vocab = vocab

        print(f"Model loaded: {model_file}")

        return self

    @staticmethod
    def _load_json_model(
        raw_data: str,
    ) -> tuple[str, dict[TokenPair, int], dict[str, int]]:
        """
        Parse and validate a JSON v2 tokenizer model.
        """

        try:
            data = json.loads(raw_data)

        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON model: {exc}") from exc

        if not isinstance(data, dict):
            raise TypeError("Model must contain a JSON object")

        model_format = data.get("format")

        if not isinstance(model_format, str):
            raise TypeError("Model format must be a string")

        if model_format != "mybpe":
            raise ValueError(f"Invalid model format: {model_format!r}")

        version = data.get("version")

        if isinstance(version, bool) or not isinstance(version, int):
            raise TypeError("Model version must be an integer")

        if version != 2:
            raise ValueError(f"Unsupported model version: {version}")

        pattern = data.get("pattern")

        if not isinstance(pattern, str):
            raise TypeError("Pre-tokenization pattern must be a string")

        special_entries = data.get("special_tokens", [])

        if not isinstance(special_entries, list):
            raise TypeError("special_tokens must be a list")

        special_tokens: dict[str, int] = {}

        for entry in special_entries:
            if not isinstance(entry, dict):
                raise TypeError("Each special token entry must be a dictionary")

            special = entry.get("token")
            raw_token_id = entry.get("id")

            if not isinstance(special, str):
                raise TypeError("Special token must be a string")

            if not special:
                raise ValueError("Special token cannot be empty")

            token_id = _validate_token_id(raw_token_id, "Special token ID")

            if token_id < 256:
                raise ValueError(f"Special token ID must be >= 256: {token_id}")

            if special in special_tokens:
                raise ValueError(f"Duplicate special token: {special}")

            special_tokens[special] = token_id

        merge_entries = data.get("merges", [])

        if not isinstance(merge_entries, list):
            raise TypeError("merges must be a list")

        merges: dict[TokenPair, int] = {}

        for entry in merge_entries:
            if not isinstance(entry, dict):
                raise TypeError("Each merge entry must be a dictionary")

            p0 = _validate_token_id(entry.get("left"), "Left merge token ID")

            p1 = _validate_token_id(entry.get("right"), "Right merge token ID")

            token_id = _validate_token_id(entry.get("id"), "Merge token ID")

            if token_id < 256:
                raise ValueError(f"Merge token ID must be >= 256: {token_id}")

            pair = (p0, p1)

            if pair in merges:
                raise ValueError(f"Duplicate merge pair: {pair}")

            merges[pair] = token_id

        return pattern, merges, special_tokens
