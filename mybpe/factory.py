"""
Tokenizer factory.

Supported:
    basic
    gpt-2
    gpt-4
"""

from .basic import BasicTokenizer
from .pretrained import GPT2Tokenizer, GPT4Tokenizer


def Tokenizer(name="basic"):
    """
    Create a tokenizer by name.

    Examples:
        Tokenizer("basic")
        Tokenizer("gpt-2")
        Tokenizer("gpt-4")
    """

    if not isinstance(name, str):
        raise TypeError("Tokenizer name must be a string")

    name = name.lower().strip()

    aliases = {
        "gpt2": "gpt-2",
        "gpt4": "gpt-4",
        "cl100k_base": "gpt-4",
    }

    name = aliases.get(name, name)

    if name == "basic":
        return BasicTokenizer()

    if name == "gpt-2":
        return GPT2Tokenizer()

    if name == "gpt-4":
        return GPT4Tokenizer()

    raise ValueError(f"Unknown tokenizer: {name}. Choose 'basic', 'gpt-2', or 'gpt-4'.")


create_tokenizer = Tokenizer
