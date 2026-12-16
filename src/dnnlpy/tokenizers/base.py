import os
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Self

type Pair = tuple[bytes, bytes]
type Word = tuple[bytes, ...]
type PairCounts = Counter[Pair]
type WordCounts = Counter[Word]
type Vocab = dict[int, bytes]
type Merges = list[Pair]

__all__ = [
    'Tokenizer',
    'Trainer',
]


class Tokenizer(ABC):
    """Abstract base class for tokenizers."""

    @classmethod
    @abstractmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[str | Sequence[str]],
        vocab_size: int,
        special_tokens: Iterable[str] = (),
    ) -> Self:
        """Train the tokenizer from an iterator of text data."""

    @abstractmethod
    def encode(self, text: str) -> list[int]:
        """Encode a string into a list of token IDs."""

    @abstractmethod
    def encode_batch(self, texts: Iterable[str]) -> list[list[int]]:
        """Encode a batch of strings into a list of lists of token IDs."""

    @abstractmethod
    def decode(self, token_ids: list[int]) -> str:
        """Decode a list of token IDs back into a string."""

    @abstractmethod
    def save(self, path: str | os.PathLike[str]) -> None:
        """Save the tokenizer to a file."""

    @classmethod
    @abstractmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """Load the tokenizer from a file."""


class Trainer(ABC):
    """Abstract base class for tokenizers trainers."""

    @abstractmethod
    def pretokenize(self, iterator: Iterable[str | Sequence[str]]) -> WordCounts:
        """Pretokenize the input texts and return a dictionary of word counts."""

    @abstractmethod
    def train_from_iterator(
        self, iterator: Iterable[str | Sequence[str]]
    ) -> tuple[Vocab, Merges]:
        """Train the tokenizer from an iterator of text data and return the vocabulary
        and merges.
        """
