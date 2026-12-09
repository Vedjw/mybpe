"""
Minimal byte-level BPE tokenizer.

Uses UTF-8 bytes as the initial vocabulary and learns
frequent adjacent pairs through BPE merging.

This is the only trainable tokenizer in the package.
"""

from .base import BaseTokenizer, get_counts, merge


class BasicTokenizer(BaseTokenizer):
    def __init__(self):
        super().__init__()

    def train(self, text: str, vocab_size: int, verbose: bool = False):
        """
        Train a byte-level BPE tokenizer.

        vocab_size includes the initial 256 byte tokens.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size < 256
        ):
            raise ValueError("vocab_size must be an integer >= 256")

        num_merges = vocab_size - 256

        ids = list(text.encode("utf-8"))

        merges = {}

        temp_vocab = {token_id: bytes([token_id]) for token_id in range(256)}

        for i in range(num_merges):
            stats = get_counts(ids)

            if not stats:
                if verbose:
                    print("No more pairs available. Stopping training.")

                break

            pair = max(stats, key=stats.__getitem__)

            token_id = 256 + i

            ids = merge(ids, pair, token_id)

            merges[pair] = token_id

            temp_vocab[token_id] = temp_vocab[pair[0]] + temp_vocab[pair[1]]

            if verbose:
                print(
                    f"merge {i + 1}/{num_merges}: "
                    f"{pair} -> {token_id} "
                    f"({temp_vocab[token_id]!r}) "
                    f"count: {stats[pair]}"
                )

        self.merges = merges
        self.vocab = self._build_vocab()

        if verbose:
            print("\nTraining completed.")
            print(f"Vocabulary size: {len(self.vocab)}")
            print(f"Number of merges: {len(self.merges)}")

        return self

    def encode(self, text: str):
        """
        Encode text into BPE token IDs.

        At each iteration, merge the available pair with
        the lowest learned merge ID.
        """

        if not isinstance(text, str):
            raise TypeError("text must be a string")

        ids = list(text.encode("utf-8"))

        while len(ids) >= 2:
            stats = get_counts(ids)

            available_pairs = [pair for pair in stats if pair in self.merges]

            if not available_pairs:
                break

            best_pair = min(available_pairs, key=lambda pair: self.merges[pair])

            token_id = self.merges[best_pair]

            ids = merge(ids, best_pair, token_id)

        return ids
