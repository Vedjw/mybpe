# mybpe

**A lightweight byte-level BPE tokenizer implementation in Python.**

Explore how Byte Pair Encoding works, train your own tokenizer, or use pretrained GPT-2 and GPT-4 tokenizers.

Inspired by Andrej Karpathy's [minbpe](https://github.com/karpathy/minbpe).

## ✨ Features

- **Basic BPE** — Train a tokenizer from scratch.
- **GPT-2** — Pretrained tokenizer using `gpt2`.
- **GPT-4** — Pretrained tokenizer using `cl100k_base`.
- **Unicode support** — Byte-level encoding for multilingual text.
- **Special tokens** — Configurable special-token handling.
- **Model persistence** — Save and load custom tokenizers using JSON v2.
- **Tested** — 121 passing tests.

## Installation

Clone the repository and install the package:

```bash
git clone https://github.com/Vedjw/mybpe.git
cd mybpe

python -m pip install -e .
```

### Development installation

Install development dependencies:

```bash
python -m pip install -e ".[dev]"
```

## Quick Start

### Train your own tokenizer

```python
from mybpe import Tokenizer

tokenizer = Tokenizer("basic")

tokenizer.train(
    "Hello world! Byte Pair Encoding is interesting.",
    vocab_size=320,
)

text = "Hello world!"
ids = tokenizer.encode(text)
decoded = tokenizer.decode(ids)

print(ids)
print(decoded)
```

### Use pretrained tokenizers

```python
from mybpe import Tokenizer

gpt2 = Tokenizer("gpt-2")
gpt4 = Tokenizer("gpt-4")

text = "Hello world! 🚀"

print(gpt2.encode(text))
print(gpt4.encode(text))
```

## Testing

The project includes 121 tests covering tokenizer training, encoding, decoding, Unicode handling, special tokens, and model persistence.

Run the test suite:

```bash
python -m pytest -v
```

## Project Structure

```text
mybpe/
├── mybpe/
│   ├── __init__.py
│   ├── py.typed
│   ├── base.py
│   ├── basic.py
│   ├── factory.py
│   └── pretrained.py
├── tests/
│   └── test_tokenizer.py
├── pyproject.toml
└── README.md
```

## Tech Stack

Python · BPE · UTF-8 · Regex · tiktoken · pytest

---

**Built to understand tokenization from the bytes up.**
