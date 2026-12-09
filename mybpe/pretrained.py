"""
Pretrained byte-level BPE tokenizers.

Supports:
- GPT-2 using the gpt2 encoding.
- GPT-4 using the cl100k_base encoding.

Both tokenizers load their pretrained vocabulary from tiktoken.

These tokenizers cannot be trained or saved in the regular
JSON v2 format because their byte permutations must also
be preserved.
"""

from collections.abc import Mapping
from itertools import pairwise
from pathlib import Path

import regex as re

from .base import BaseTokenizer, get_counts, merge, render_token


def bpe(mergeable_ranks, token, max_rank=None):
    """
    Reconstruct the BPE pieces of a token using merge ranks.

    Only merges whose rank is lower than max_rank are applied.
    """

    parts = [bytes([b]) for b in token]

    while len(parts) > 1:
        min_idx = None
        min_rank = None

        for i, (left, right) in enumerate(pairwise(parts)):
            rank = mergeable_ranks.get(left + right)

            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx = i
                min_rank = rank

        if min_idx is None or (max_rank is not None and min_rank >= max_rank):
            break

        parts = (
            parts[:min_idx]
            + [parts[min_idx] + parts[min_idx + 1]]
            + parts[min_idx + 2 :]
        )

    return parts


def recover_merges(mergeable_ranks):
    """
    Recover the original pairwise BPE merge rules.

    The pretrained vocabulary stores token byte sequences
    and their ranks, rather than the original merge pairs.
    """

    merges = {}

    ordered_tokens = sorted(mergeable_ranks.items(), key=lambda item: item[1])

    for token, rank in ordered_tokens:
        if len(token) == 1:
            continue

        parts = bpe(mergeable_ranks, token, max_rank=rank)

        if len(parts) != 2:
            raise ValueError(f"Could not recover merge for token rank {rank}")

        left_rank = mergeable_ranks.get(parts[0])
        right_rank = mergeable_ranks.get(parts[1])

        if left_rank is None or right_rank is None:
            raise ValueError(f"Missing component rank for token rank {rank}")

        pair = (left_rank, right_rank)

        if pair in merges:
            raise ValueError(f"Duplicate recovered merge: {pair}")

        merges[pair] = rank

    return merges


class PretrainedTokenizer(BaseTokenizer):
    """
    Shared implementation for pretrained tiktoken encodings.

    Handles:
    - Loading pretrained mergeable ranks.
    - Reconstructing merge rules.
    - Byte permutation.
    - Regex pre-tokenization.
    - Special tokens.
    - Encoding and decoding.
    """

    def __init__(self, encoding_name):

        super().__init__()

        try:
            import tiktoken

        except ImportError as exc:
            raise ImportError(
                "Pretrained tokenizers require tiktoken. "
                "Install it using: pip install tiktoken"
            ) from exc

        self.encoding_name = encoding_name

        self.encoding = tiktoken.get_encoding(encoding_name)

        mergeable_ranks = dict(self.encoding._mergeable_ranks)

        self.pattern = self.encoding._pat_str

        try:
            self.compiled_pattern = re.compile(self.pattern)

        except re.error as exc:
            raise ValueError(f"Invalid pretrained regex pattern: {exc}") from exc

        self.merges = recover_merges(mergeable_ranks)

        self.special_tokens = dict(self.encoding._special_tokens)

        self.inverse_special_tokens = {
            token_id: token for token, token_id in self.special_tokens.items()
        }

        self.byte_shuffle = {}

        for byte_value in range(256):
            rank = mergeable_ranks.get(bytes([byte_value]))

            if rank is None:
                raise ValueError(f"Missing pretrained byte token: {byte_value}")

            self.byte_shuffle[byte_value] = rank

        if set(self.byte_shuffle.values()) != set(range(256)):
            raise ValueError("Invalid pretrained byte permutation")

        self.inverse_byte_shuffle = {
            rank: byte_value for byte_value, rank in self.byte_shuffle.items()
        }

        self.vocab = self._build_vocab()

        if len(self.merges) != len(mergeable_ranks) - 256:
            raise ValueError(
                "Recovered merge count does not match the pretrained vocabulary"
            )

    def _split_text(self, text):
        """
        Split text using the exact pretrained regex pattern.

        Verifies that every character is covered by the pattern.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if not text:
            return []

        chunks = []
        position = 0

        for match in self.compiled_pattern.finditer(text):
            if match.start() != position:
                raise ValueError(
                    f"Regex pattern did not cover text at position {position}"
                )

            if match.end() == match.start():
                raise ValueError("Regex pattern produced an empty match")

            chunks.append(match.group(0))
            position = match.end()

        if position != len(text):
            raise ValueError(
                f"Regex pattern did not cover the entire text "
                f"starting at position {position}"
            )

        return chunks

    def _encode_chunk(self, text_bytes):
        """
        Apply the pretrained byte permutation and BPE merges.
        """

        shuffled_bytes = bytes(self.byte_shuffle[b] for b in text_bytes)

        ids = list(shuffled_bytes)

        while len(ids) >= 2:
            stats = get_counts(ids)

            available_pairs = [pair for pair in stats if pair in self.merges]

            if not available_pairs:
                break

            best_pair = min(available_pairs, key=lambda pair: self.merges[pair])

            token_id = self.merges[best_pair]

            ids = merge(ids, best_pair, token_id)

        return ids

    def encode_ordinary(self, text):
        """
        Encode ordinary text without special-token interpretation.
        """

        chunks = self._split_text(text)

        ids = []

        for chunk in chunks:
            chunk_bytes = chunk.encode("utf-8")

            ids.extend(self._encode_chunk(chunk_bytes))

        return ids

    def encode(self, text, allowed_special="none_raise"):
        """
        Encode text with configurable special-token handling.

        allowed_special:

            "all":
                Recognize all registered special tokens.

            "none":
                Treat special-token spellings as ordinary text.

            "none_raise":
                Raise an error if a special-token spelling occurs.

            set:
                Recognize only selected special tokens.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if allowed_special == "all":
            special = self.special_tokens

        elif allowed_special == "none":
            special = {}

        elif allowed_special == "none_raise":
            encountered = [token for token in self.special_tokens if token in text]

            if encountered:
                raise ValueError(
                    f"Special tokens found in text: {encountered}. "
                    "Use allowed_special='all' or 'none'."
                )

            special = {}

        elif isinstance(allowed_special, (set, frozenset)):
            unknown = allowed_special.difference(self.special_tokens)

            if unknown:
                raise ValueError(f"Unknown special tokens: {unknown}")

            special = {
                token: token_id
                for token, token_id in self.special_tokens.items()
                if token in allowed_special
            }

        else:
            raise ValueError(f"Invalid allowed_special value: {allowed_special!r}")

        if not special:
            return self.encode_ordinary(text)

        special_pattern = re.compile(
            "|".join(
                re.escape(token) for token in sorted(special, key=len, reverse=True)
            )
        )

        ids = []
        position = 0

        for match in special_pattern.finditer(text):
            ordinary_text = text[position : match.start()]

            if ordinary_text:
                ids.extend(self.encode_ordinary(ordinary_text))

            ids.append(special[match.group(0)])

            position = match.end()

        remaining_text = text[position:]

        if remaining_text:
            ids.extend(self.encode_ordinary(remaining_text))

        return ids

    def decode(self, tokens):
        """
        Decode pretrained token IDs.

        Ordinary tokens are unshuffled before UTF-8 decoding.
        Special tokens are decoded directly.
        """

        text_bytes = bytearray()

        for token_id in tokens:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise TypeError(
                    f"Token ID must be an integer, got {type(token_id).__name__}"
                )

            if token_id in self.inverse_special_tokens:
                special = self.inverse_special_tokens[token_id]

                text_bytes.extend(special.encode("utf-8"))

            elif token_id in self.vocab:
                token_bytes = self.vocab[token_id]

                original_bytes = bytes(
                    self.inverse_byte_shuffle[b] for b in token_bytes
                )

                text_bytes.extend(original_bytes)

            else:
                raise ValueError(f"Invalid token ID: {token_id}")

        return bytes(text_bytes).decode("utf-8", errors="replace")

    def register_special_tokens(self, special_tokens):
        """
        Register additional special tokens.

        Existing special-token mappings are retained.
        """

        if not isinstance(special_tokens, Mapping):
            raise TypeError("special_tokens must be a dictionary or mapping")

        updated = dict(self.special_tokens)
        used_ids = set(updated.values())

        for token, token_id in special_tokens.items():
            if not isinstance(token, str) or not token:
                raise ValueError("Special token must be a non-empty string")

            if (
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 256
            ):
                raise ValueError(f"Invalid special token ID: {token_id}")

            if token in updated and updated[token] != token_id:
                raise ValueError(f"Special token already registered: {token}")

            if token_id in used_ids and updated.get(token) != token_id:
                raise ValueError(f"Duplicate special token ID: {token_id}")

            updated[token] = token_id
            used_ids.add(token_id)

        vocab = self._build_vocab_from(self.merges, updated)

        self.special_tokens = updated

        self.inverse_special_tokens = {
            token_id: token for token, token_id in updated.items()
        }

        self.vocab = vocab

        return self

    def save(self, file_prefix):
        raise NotImplementedError(
            "Pretrained models require their byte permutation "
            "to be saved as well. Use save_vocab() for inspection."
        )

    def load(self, model_file):
        raise NotImplementedError(
            "Pretrained tokenizers load their official vocabulary through tiktoken."
        )

    def save_vocab(self, vocab_file):
        """
        Export the original pretrained vocabulary for inspection.

        This file is not intended to be loaded again.
        """

        vocab_file = Path(vocab_file)

        vocab_file.parent.mkdir(parents=True, exist_ok=True)

        vocab = {rank: bytes([self.inverse_byte_shuffle[rank]]) for rank in range(256)}

        for (p0, p1), token_id in sorted(self.merges.items(), key=lambda item: item[1]):
            vocab[token_id] = vocab[p0] + vocab[p1]

        inverted_merges = {token_id: pair for pair, token_id in self.merges.items()}

        with open(vocab_file, "w", encoding="utf-8") as f:
            for token_id, token in sorted(vocab.items()):
                s = render_token(token)

                if token_id in inverted_merges:
                    tk0, tk1 = inverted_merges[token_id]

                    s0 = render_token(vocab[tk0])
                    s1 = render_token(vocab[tk1])

                    f.write(f"[{s0}][{s1}] -> [{s}] {token_id}\n")

                else:
                    f.write(f"[{s}] {token_id}\n")

        print(f"Vocabulary saved: {vocab_file}")


class GPT2Tokenizer(PretrainedTokenizer):
    """
    Pretrained GPT-2 tokenizer using tiktoken's gpt2 encoding.
    """

    def __init__(self):
        super().__init__("gpt2")


class GPT4Tokenizer(PretrainedTokenizer):
    """
    Pretrained GPT-4 tokenizer using tiktoken's cl100k_base encoding.
    """

    def __init__(self):
        super().__init__("cl100k_base")
