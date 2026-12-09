"""
Comprehensive test suite for the mybpe tokenizer package.

Implementations:
    BasicTokenizer:
        Trainable byte-level BPE tokenizer.

    GPT2Tokenizer:
        Pretrained GPT-2 tokenizer.

    GPT4Tokenizer:
        Pretrained GPT-4 cl100k_base tokenizer.

Run:
    pytest -v test_tokenizer.py

Coverage:
    - Utility functions
    - Pair counting and merging
    - Base tokenizer
    - Basic tokenizer training
    - Encoding and decoding
    - Unicode handling
    - Deterministic training
    - JSON v2 save/load
    - GPT-2 pretrained tokenizer
    - GPT-4 pretrained tokenizer
    - Special tokens
    - Factory selection
    - Error handling
"""

import json
from pathlib import Path
from typing import Any, cast

import pytest
import tiktoken

from mybpe import (
    BaseTokenizer,
    BasicTokenizer,
    GPT2Tokenizer,
    GPT4Tokenizer,
    PretrainedTokenizer,
    Tokenizer,
    bpe,
    create_tokenizer,
    get_counts,
    merge,
    recover_merges,
    render_token,
    replace_control_chars,
)

CORPUS = (
    "Hello world! This is a byte-level BPE tokenizer.\n"
    "Hello world! Learning byte pair encoding.\n"
    "Machine learning and deep learning.\n"
    "GPT-2 and GPT-4 use different tokenization strategies.\n"
    "नमस्ते दुनिया! café 🚀\n"
) * 50

PRETRAINED_CONFIGS = [
    ("gpt-2", "gpt2"),
    ("gpt-4", "cl100k_base"),
]


# ============================================================
# Utility functions
# ============================================================


def test_get_counts() -> None:
    tokens = [97, 98, 97, 98]

    counts = get_counts(tokens)

    assert counts == {
        (97, 98): 2,
        (98, 97): 1,
    }


def test_get_counts_accumulation() -> None:
    counts = {(97, 98): 5}

    get_counts([97, 98, 97], counts)

    assert counts == {
        (97, 98): 6,
        (98, 97): 1,
    }


def test_get_counts_empty() -> None:
    assert get_counts([]) == {}
    assert get_counts([97]) == {}


def test_merge() -> None:
    tokens = [97, 98, 97, 98]

    result = merge(tokens, (97, 98), 256)

    assert result == [256, 256]


def test_merge_overlapping() -> None:
    tokens = [97, 97, 97]

    result = merge(tokens, (97, 97), 256)

    assert result == [256, 97]


def test_merge_no_match() -> None:
    tokens = [97, 98, 99]

    result = merge(tokens, (100, 101), 256)

    assert result == tokens


def test_merge_empty() -> None:
    assert merge([], (97, 98), 256) == []


def test_merge_invalid_pair() -> None:
    with pytest.raises(TypeError):
        merge(
            [97, 98],
            cast(Any, [97, 98]),
            256,
        )


def test_replace_control_chars() -> None:
    result = replace_control_chars("hello\nworld\t")

    assert isinstance(result, str)
    assert "hello" in result
    assert "world" in result


def test_render_token() -> None:
    assert render_token(b"hello") == "hello"

    result = render_token(b"\xff")

    assert isinstance(result, str)
    assert result


# ============================================================
# BaseTokenizer
# ============================================================


def test_base_initialization() -> None:
    tokenizer = BaseTokenizer()

    assert tokenizer.merges == {}
    assert tokenizer.pattern == ""
    assert len(tokenizer.vocab) == 256

    for token_id in range(256):
        assert tokenizer.vocab[token_id] == bytes([token_id])


def test_base_vocabulary() -> None:
    tokenizer = BaseTokenizer()

    assert tokenizer.vocab[97] == b"a"
    assert tokenizer.vocab[98] == b"b"
    assert tokenizer.vocab[255] == bytes([255])


def test_base_decode() -> None:
    tokenizer = BaseTokenizer()

    assert tokenizer.decode([104, 101, 108, 108, 111]) == "hello"


def test_base_decode_unicode() -> None:
    tokenizer = BaseTokenizer()

    text = "Hello नमस्ते café 🚀"

    encoded = list(text.encode("utf-8"))

    assert tokenizer.decode(encoded) == text


def test_base_decode_empty() -> None:
    tokenizer = BaseTokenizer()

    assert tokenizer.decode([]) == ""


def test_base_decode_invalid_token() -> None:
    tokenizer = BaseTokenizer()

    with pytest.raises(ValueError):
        tokenizer.decode([999999])


# ============================================================
# BasicTokenizer fixtures
# ============================================================


@pytest.fixture
def basic_tokenizer() -> BasicTokenizer:
    tokenizer = BasicTokenizer()

    tokenizer.train(
        CORPUS,
        vocab_size=320,
    )

    return tokenizer


# ============================================================
# BasicTokenizer initialization and training
# ============================================================


def test_basic_factory() -> None:
    tokenizer = Tokenizer("basic")

    assert isinstance(tokenizer, BasicTokenizer)
    assert isinstance(tokenizer, BaseTokenizer)


def test_basic_initialization() -> None:
    tokenizer = BasicTokenizer()

    assert tokenizer.merges == {}
    assert len(tokenizer.vocab) == 256


def test_basic_training(
    basic_tokenizer: BasicTokenizer,
) -> None:
    assert len(basic_tokenizer.merges) == 64

    assert len(basic_tokenizer.vocab) == 320


def test_basic_merge_ids(
    basic_tokenizer: BasicTokenizer,
) -> None:
    merge_ids = sorted(basic_tokenizer.merges.values())

    assert merge_ids == list(range(256, 320))


def test_basic_vocabulary_consistency(
    basic_tokenizer: BasicTokenizer,
) -> None:
    tokenizer = basic_tokenizer

    for (left, right), token_id in tokenizer.merges.items():
        assert tokenizer.vocab[token_id] == (
            tokenizer.vocab[left] + tokenizer.vocab[right]
        )


def test_basic_training_deterministic() -> None:
    tokenizer1 = BasicTokenizer()
    tokenizer2 = BasicTokenizer()

    tokenizer1.train(CORPUS, 320)
    tokenizer2.train(CORPUS, 320)

    assert tokenizer1.merges == tokenizer2.merges
    assert tokenizer1.vocab == tokenizer2.vocab


def test_basic_invalid_vocab_size() -> None:
    tokenizer = BasicTokenizer()

    with pytest.raises((ValueError, AssertionError)):
        tokenizer.train("hello", 100)


def test_basic_invalid_text_type() -> None:
    tokenizer = BasicTokenizer()

    with pytest.raises(TypeError):
        tokenizer.train(cast(Any, 123), 300)


def test_basic_invalid_vocab_type() -> None:
    tokenizer = BasicTokenizer()

    with pytest.raises((TypeError, ValueError)):
        tokenizer.train("hello", cast(Any, True))


# ============================================================
# BasicTokenizer encoding and decoding
# ============================================================


def test_basic_encoding(
    basic_tokenizer: BasicTokenizer,
) -> None:
    encoded = basic_tokenizer.encode(CORPUS)

    assert isinstance(encoded, list)

    assert all(isinstance(token_id, int) for token_id in encoded)

    assert all(token_id in basic_tokenizer.vocab for token_id in encoded)


def test_basic_decoding(
    basic_tokenizer: BasicTokenizer,
) -> None:
    encoded = basic_tokenizer.encode(CORPUS)

    decoded = basic_tokenizer.decode(encoded)

    assert decoded == CORPUS


def test_basic_roundtrip(
    basic_tokenizer: BasicTokenizer,
) -> None:
    samples = [
        "hello",
        "hello world",
        "machine learning",
        "123456789",
        "special characters !@#$%^&*()",
        "नमस्ते दुनिया",
        "café résumé",
        "🚀🌍🔥",
        "你好世界",
        "こんにちは",
        "مرحبا بالعالم",
        "",
    ]

    for text in samples:
        encoded = basic_tokenizer.encode(text)
        decoded = basic_tokenizer.decode(encoded)

        assert decoded == text


def test_basic_unseen_text(
    basic_tokenizer: BasicTokenizer,
) -> None:
    samples = [
        "transformers",
        "convolutional neural networks",
        "xyzxyzxyz",
        "123456789",
        "completely unseen vocabulary",
    ]

    for text in samples:
        encoded = basic_tokenizer.encode(text)

        assert basic_tokenizer.decode(encoded) == text


def test_basic_empty_input(
    basic_tokenizer: BasicTokenizer,
) -> None:
    assert basic_tokenizer.encode("") == []
    assert basic_tokenizer.decode([]) == ""


def test_basic_invalid_encoding(
    basic_tokenizer: BasicTokenizer,
) -> None:
    with pytest.raises(TypeError):
        basic_tokenizer.encode(cast(Any, 123))


# ============================================================
# JSON v2 serialization
# ============================================================


def test_basic_save(
    tmp_path: Path,
    basic_tokenizer: BasicTokenizer,
) -> None:
    prefix = str(tmp_path / "basic_tokenizer")

    basic_tokenizer.save(prefix)

    assert (tmp_path / "basic_tokenizer.model").is_file()
    assert (tmp_path / "basic_tokenizer.vocab").is_file()


def test_basic_json_format(
    tmp_path: Path,
    basic_tokenizer: BasicTokenizer,
) -> None:
    prefix = str(tmp_path / "basic_tokenizer")

    basic_tokenizer.save(prefix)

    model_file = tmp_path / "basic_tokenizer.model"

    data = json.loads(model_file.read_text(encoding="utf-8"))

    assert data["format"] == "mybpe"
    assert data["version"] == 2
    assert isinstance(data["pattern"], str)
    assert isinstance(data["merges"], list)
    assert isinstance(data["special_tokens"], list)

    assert len(data["merges"]) == len(basic_tokenizer.merges)


def test_basic_load_roundtrip(
    tmp_path: Path,
    basic_tokenizer: BasicTokenizer,
) -> None:
    prefix = str(tmp_path / "basic_tokenizer")

    basic_tokenizer.save(prefix)

    loaded = BasicTokenizer()

    loaded.load(prefix + ".model")

    assert loaded.merges == basic_tokenizer.merges
    assert loaded.vocab == basic_tokenizer.vocab
    assert loaded.pattern == basic_tokenizer.pattern

    original_ids = basic_tokenizer.encode(CORPUS)
    loaded_ids = loaded.encode(CORPUS)

    assert loaded_ids == original_ids
    assert loaded.decode(loaded_ids) == CORPUS


def test_basic_load_missing_file(
    tmp_path: Path,
) -> None:
    tokenizer = BasicTokenizer()

    with pytest.raises(FileNotFoundError):
        tokenizer.load(tmp_path / "missing.model")


def test_basic_load_wrong_extension(
    tmp_path: Path,
) -> None:
    tokenizer = BasicTokenizer()

    with pytest.raises(ValueError):
        tokenizer.load(tmp_path / "model.txt")


def test_basic_load_invalid_json(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "invalid.model"

    model_file.write_text(
        "{invalid json",
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        BasicTokenizer().load(model_file)


def test_basic_load_wrong_version(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "wrong_version.model"

    model_file.write_text(
        json.dumps(
            {
                "format": "mybpe",
                "version": 1,
                "pattern": "",
                "special_tokens": [],
                "merges": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        BasicTokenizer().load(model_file)


def test_basic_load_invalid_format(
    tmp_path: Path,
) -> None:
    model_file = tmp_path / "invalid_format.model"

    model_file.write_text(
        json.dumps(
            {
                "format": "other",
                "version": 2,
                "pattern": "",
                "special_tokens": [],
                "merges": [],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        BasicTokenizer().load(model_file)


def test_basic_load_preserves_state_on_failure(
    tmp_path: Path,
    basic_tokenizer: BasicTokenizer,
) -> None:
    prefix = str(tmp_path / "valid")

    basic_tokenizer.save(prefix)

    loaded = BasicTokenizer()
    loaded.load(prefix + ".model")

    original_merges = loaded.merges.copy()
    original_vocab = loaded.vocab.copy()

    invalid_file = tmp_path / "invalid.model"

    invalid_file.write_text(
        '{"format":"mybpe","version":1}',
        encoding="utf-8",
    )

    with pytest.raises(ValueError):
        loaded.load(invalid_file)

    assert loaded.merges == original_merges
    assert loaded.vocab == original_vocab


# ============================================================
# Factory selection
# ============================================================


def test_factory_basic() -> None:
    assert isinstance(
        Tokenizer("basic"),
        BasicTokenizer,
    )


def test_factory_gpt2() -> None:
    assert isinstance(
        Tokenizer("gpt-2"),
        GPT2Tokenizer,
    )


def test_factory_gpt4() -> None:
    assert isinstance(
        Tokenizer("gpt-4"),
        GPT4Tokenizer,
    )


def test_factory_aliases() -> None:
    assert isinstance(
        Tokenizer("gpt2"),
        GPT2Tokenizer,
    )

    assert isinstance(
        Tokenizer("gpt4"),
        GPT4Tokenizer,
    )

    assert isinstance(
        Tokenizer("cl100k_base"),
        GPT4Tokenizer,
    )


def test_factory_create_tokenizer() -> None:
    assert isinstance(
        create_tokenizer("basic"),
        BasicTokenizer,
    )


def test_factory_invalid_name() -> None:
    with pytest.raises(ValueError):
        Tokenizer("unknown")


def test_factory_invalid_type() -> None:
    with pytest.raises(TypeError):
        Tokenizer(cast(Any, 123))


# ============================================================
# Pretrained tokenizer fixtures
# ============================================================


@pytest.fixture(
    scope="module",
    params=PRETRAINED_CONFIGS,
    ids=["gpt-2", "gpt-4"],
)
def pretrained(
    request: pytest.FixtureRequest,
) -> tuple[PretrainedTokenizer, tiktoken.Encoding]:
    name, encoding_name = request.param

    tokenizer = Tokenizer(name)

    reference = tiktoken.get_encoding(encoding_name)

    assert isinstance(tokenizer, PretrainedTokenizer)

    return tokenizer, reference


# ============================================================
# Pretrained initialization
# ============================================================


def test_pretrained_factory(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    assert isinstance(tokenizer, PretrainedTokenizer)
    assert isinstance(tokenizer, BaseTokenizer)


def test_pretrained_vocabulary(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, reference = pretrained

    assert len(tokenizer.merges) == (len(reference._mergeable_ranks) - 256)

    assert len(tokenizer.vocab) == (
        len(reference._mergeable_ranks) + len(tokenizer.special_tokens)
    )


def test_pretrained_special_tokens(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    assert isinstance(tokenizer.special_tokens, dict)

    assert len(tokenizer.special_tokens) > 0

    for token, token_id in tokenizer.special_tokens.items():
        assert isinstance(token, str)
        assert isinstance(token_id, int)


def test_pretrained_no_training(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    assert not callable(getattr(tokenizer, "train", None))


# ============================================================
# Pretrained encoding comparison
# ============================================================


@pytest.mark.parametrize(
    "text",
    [
        "Hello world!",
        "The quick brown fox jumps over the lazy dog.",
        "Machine learning and deep learning.",
        "Hello नमस्ते café 🚀",
        "12345678901234567890",
        "def train(self, text, vocab_size):",
        "こんにちは世界",
        "مرحبا بالعالم",
        "",
        "multiple     spaces\n\nand newlines\t",
        "One, two, three... punctuation!!!",
        "This is a test of pretrained BPE tokenization.",
    ],
)
def test_pretrained_encode_matches_tiktoken(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
    text: str,
) -> None:
    tokenizer, reference = pretrained

    our_ids = tokenizer.encode(text)

    reference_ids = reference.encode(text)

    assert our_ids == reference_ids, (
        f"Token mismatch for {text!r}\n"
        f"Our IDs: {our_ids}\n"
        f"Reference IDs: {reference_ids}"
    )


@pytest.mark.parametrize(
    "text",
    [
        "Hello world!",
        "नमस्ते दुनिया 🚀",
        "café naïve résumé",
        "你好世界",
        "こんにちは",
        "مرحبا بالعالم",
        "The tokenizer should preserve whitespace.",
        "",
    ],
)
def test_pretrained_decode(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
    text: str,
) -> None:
    tokenizer, reference = pretrained

    ids = reference.encode(text)

    assert tokenizer.decode(ids) == text


def test_pretrained_decode_matches_tiktoken(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, reference = pretrained

    samples = [
        "Hello world!",
        "A long paragraph with punctuation, numbers 12345, and Unicode 🚀.",
        "नमस्ते café",
    ]

    for text in samples:
        ids = reference.encode(text)

        assert tokenizer.decode(ids) == reference.decode(ids)


# ============================================================
# Pretrained special token handling
# ============================================================


def test_pretrained_encode_all_special(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, reference = pretrained

    special = next(iter(tokenizer.special_tokens))

    text = f"Hello {special} world"

    our_ids = tokenizer.encode(
        text,
        allowed_special="all",
    )

    reference_ids = reference.encode(
        text,
        allowed_special="all",
    )

    assert our_ids == reference_ids

    assert tokenizer.decode(our_ids) == text


def test_pretrained_encode_none_raise(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    special = next(iter(tokenizer.special_tokens))

    text = f"Hello {special} world"

    with pytest.raises(ValueError):
        tokenizer.encode(
            text,
            allowed_special="none_raise",
        )


def test_pretrained_encode_none(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    special = next(iter(tokenizer.special_tokens))

    text = f"Hello {special} world"

    encoded = tokenizer.encode(
        text,
        allowed_special="none",
    )

    assert tokenizer.decode(encoded) == text

    assert tokenizer.special_tokens[special] not in encoded


def test_pretrained_encode_selected_special(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, reference = pretrained

    special = next(iter(tokenizer.special_tokens))

    text = f"Hello {special} world"

    our_ids = tokenizer.encode(
        text,
        allowed_special="all",
    )

    reference_ids = reference.encode(
        text,
        allowed_special={special},
    )

    assert our_ids == reference_ids


def test_pretrained_invalid_special(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    with pytest.raises(ValueError):
        tokenizer.encode(
            "Hello",
            allowed_special=cast(Any, {"<|unknown_token|>"}),
        )


# ============================================================
# BPE merge reconstruction
# ============================================================


def test_bpe_helper() -> None:
    mergeable_ranks = {
        b"a": 0,
        b"b": 1,
        b"c": 2,
        b"ab": 3,
        b"abc": 4,
    }

    parts = bpe(
        mergeable_ranks,
        b"abc",
    )

    assert parts == [b"abc"]


def test_bpe_max_rank() -> None:
    mergeable_ranks = {
        b"a": 0,
        b"b": 1,
        b"c": 2,
        b"ab": 3,
        b"abc": 4,
    }

    parts = bpe(
        mergeable_ranks,
        b"abc",
        max_rank=3,
    )

    assert parts == [b"a", b"b", b"c"]


def test_recover_merges(
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, reference = pretrained

    recovered = recover_merges(reference._mergeable_ranks)

    assert recovered == tokenizer.merges


# ============================================================
# Pretrained vocabulary export
# ============================================================


def test_pretrained_save_vocab(
    tmp_path: Path,
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    vocab_file = tmp_path / "pretrained.vocab"

    tokenizer.save_vocab(str(vocab_file))

    assert vocab_file.is_file()
    assert vocab_file.stat().st_size > 0

    lines = vocab_file.read_text(encoding="utf-8").splitlines()

    assert len(lines) == (256 + len(tokenizer.merges))


# ============================================================
# Pretrained serialization restrictions
# ============================================================


def test_pretrained_save_not_supported(
    tmp_path: Path,
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    with pytest.raises(NotImplementedError):
        tokenizer.save(str(tmp_path / "pretrained"))


def test_pretrained_load_not_supported(
    tmp_path: Path,
    pretrained: tuple[
        PretrainedTokenizer,
        tiktoken.Encoding,
    ],
) -> None:
    tokenizer, _ = pretrained

    with pytest.raises(NotImplementedError):
        tokenizer.load(tmp_path / "pretrained.model")


# ============================================================
# Public exports
# ============================================================


def test_public_exports() -> None:
    import mybpe

    expected_exports = [
        "BaseTokenizer",
        "BasicTokenizer",
        "GPT2Tokenizer",
        "GPT4Tokenizer",
        "PretrainedTokenizer",
        "Tokenizer",
        "bpe",
        "create_tokenizer",
        "get_counts",
        "merge",
        "recover_merges",
        "render_token",
        "replace_control_chars",
    ]

    for name in expected_exports:
        assert hasattr(mybpe, name)


# ============================================================
# Final smoke test
# ============================================================


def test_complete_basic_workflow(
    tmp_path: Path,
) -> None:
    tokenizer = BasicTokenizer()

    tokenizer.train(
        CORPUS,
        vocab_size=320,
    )

    text = "Hello world! नमस्ते 🚀"

    ids = tokenizer.encode(text)

    assert tokenizer.decode(ids) == text

    prefix = str(tmp_path / "smoke_test")

    tokenizer.save(prefix)

    loaded = BasicTokenizer()

    loaded.load(prefix + ".model")

    assert loaded.encode(text) == ids
    assert loaded.decode(ids) == text


def test_complete_gpt2_workflow() -> None:
    tokenizer = Tokenizer("gpt-2")

    text = "Hello world! This is GPT-2."

    ids = tokenizer.encode(text)

    assert tokenizer.decode(ids) == text


def test_complete_gpt4_workflow() -> None:
    tokenizer = Tokenizer("gpt-4")

    text = "Hello world! This is GPT-4. नमस्ते 🚀"

    ids = tokenizer.encode(text)

    assert tokenizer.decode(ids) == text
