"""Byte-pair encoding (BPE) tokenizer.

This is a straightforward, unoptimized implementation of byte-level BPE as described by
Sennrich et al. (2016).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from itertools import pairwise
from typing import Self, override

from .base import BPETokenizerBase, BPETrainerBase

type Pair = tuple[bytes, bytes]
type Word = tuple[bytes, ...]
type PairCounts = Counter[Pair]
type WordCounts = Counter[Word]
type Vocab = dict[int, bytes]
type Merges = list[Pair]

__all__ = [
    'BPETokenizer',
    'BPETrainer',
]


class BPETokenizer(BPETokenizerBase):
    """Encode text to token IDs and decode them back with a trained BPE model.

    Encoding first splits the text on special tokens, which map straight to their own
    IDs. The rest is split with the GPT-2 pattern, matching the pre-tokenization of
    :class:`BPETrainer`. Each pre-token is turned into single bytes, then merged by
    applying the learned merges in the order they were learned. The pattern preserves
    whitespace, so a model with the full byte alphabet can round-trip text.

    Args:
        vocab (Vocab): Mapping from token IDs to token bytes.
        merges (Merges): Token pairs in the order they were learned.
        special_tokens (Iterable[str], optional): Special tokens to add to the
            vocabulary. Defaults to no special tokens.
        ignore_case (bool, optional): Whether to match the GPT-2 pattern
            case-insensitively. Defaults to ``False``.

    Examples:
        >>> vocab = {0: b'a', 1: b'b', 2: b'ab'}
        >>> tokenizer = BPETokenizer(vocab, [(b'a', b'b')])
        >>> tokenizer.encode('ab')
        [2]
    """

    def __init__(
        self,
        vocab: Vocab,
        merges: Merges,
        special_tokens: Iterable[str] = (),
        ignore_case: bool = False,
    ) -> None:
        super().__init__(
            vocab,
            merges,
            special_tokens=special_tokens,
            ignore_case=ignore_case,
        )

    @override
    @classmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[str | Sequence[str]],
        vocab_size: int,
        special_tokens: Iterable[str] = (),
        ignore_case: bool = False,
    ) -> Self:
        """Train a tokenizer with :class:`BPETrainer`.

        Args:
            iterator (Iterable[str | Sequence[str]]): Texts or batches of texts.
            vocab_size (int): Maximum vocabulary size, including special tokens and the
                256 single-byte tokens.
            special_tokens (Iterable[str], optional): Special tokens to add to the
                vocabulary. Defaults to no special tokens.
            ignore_case (bool, optional): Whether to match the GPT-2 pattern
                case-insensitively. Defaults to ``False``.

        Returns:
            Self: The trained tokenizer.

        Raises:
            TypeError: If ``iterator`` is a single string.
            ValueError: If ``vocab_size`` cannot fit all special tokens and the 256
                single-byte tokens.

        Examples:
            >>> texts = [['ab', 'ab']]
            >>> tokenizer = BPETokenizer.train_from_iterator(iter(texts), 300)
            >>> tokenizer.encode('ab')
            [256]
        """
        trainer = BPETrainer(
            vocab_size,
            special_tokens=special_tokens,
            ignore_case=ignore_case,
        )
        vocab, merges = trainer.train_from_iterator(iterator)
        return cls(
            vocab,
            merges,
            special_tokens=trainer.special_tokens,
            ignore_case=trainer.ignore_case,
        )


class BPETrainer(BPETrainerBase):
    """Train a byte-level BPE vocabulary and merge list.

    The vocabulary is initialized with the special tokens followed by the 256
    single-byte values. Training then repeatedly merges the most frequent pair of
    adjacent tokens, breaking ties by taking the lexicographically greater pair, until
    the vocabulary reaches ``vocab_size`` or no pairs are left.

    Training reads an iterator of texts, like Hugging Face Tokenizers
    ``train_from_iterator``. Each text is a separate document. Pre-tokenization splits
    each text with the GPT-2 pattern, which keeps a leading space as part of the word.
    Text is split at special tokens before pre-tokenization. Merges stay within each
    resulting pre-token.

    Args:
        vocab_size (int): Maximum vocabulary size, including special tokens and the 256
            single-byte tokens.
        special_tokens (Iterable[str], optional): Special tokens to add to the
            vocabulary. Defaults to no special tokens.
        ignore_case (bool, optional): Whether to match the GPT-2 pattern
            case-insensitively. Defaults to ``False``.

    Raises:
        ValueError: If ``vocab_size`` cannot fit all special tokens and the 256
            single-byte tokens.

    Examples:
        >>> trainer = BPETrainer(vocab_size=300)
        >>> vocab, merges = trainer.train_from_iterator(['ab'])
        >>> vocab[256]
        b'ab'
    """

    def __init__(
        self,
        vocab_size: int,
        special_tokens: Iterable[str] = (),
        ignore_case: bool = False,
    ) -> None:
        super().__init__(
            vocab_size,
            special_tokens=special_tokens,
            ignore_case=ignore_case,
        )

    def _count_pairs(self, word_freq: WordCounts) -> PairCounts:
        """Count the frequency of each adjacent pair in the words.

        Args:
            word_freq (WordCounts): Pre-token frequencies.

        Returns:
            PairCounts: The frequency of each adjacent pair.
        """
        pair_freq: PairCounts = Counter()

        for word, freq in word_freq.items():
            for pair in pairwise(word):
                pair_freq[pair] += freq

        return pair_freq

    @override
    def train_from_iterator(
        self,
        iterator: Iterable[str | Sequence[str]],
    ) -> tuple[Vocab, Merges]:
        """Train BPE on an iterator of texts.

        The most frequent adjacent token pair is repeatedly merged until the vocabulary
        reaches ``vocab_size`` or no mergeable pairs remain. Ties are broken by choosing
        the lexicographically greater pair.

        Args:
            iterator (Iterable[str | Sequence[str]]): Texts or batches of texts.

        Returns:
            tuple[Vocab, Merges]: The vocabulary and the merges in learned order.

        Raises:
            TypeError: If ``iterator`` is a single string.

        Examples:
            >>> trainer = BPETrainer(vocab_size=257)
            >>> vocab, merges = trainer.train_from_iterator(['ab'])
            >>> merges
            [(b'a', b'b')]
        """
        vocab = self._init_vocab()

        word_freq = self.pretokenize(iterator)
        merges: Merges = []

        while len(vocab) < self.vocab_size:
            pair_freq = self._count_pairs(word_freq)
            if not pair_freq:
                break

            # Most frequent pair. Ties go to the lexicographically greater pair.
            best_pair = max(pair_freq, key=lambda p: (pair_freq[p], p))
            merges.append(best_pair)

            # Assign a new token ID to the merged pair and add it to the vocabulary.
            new_token = best_pair[0] + best_pair[1]
            vocab[len(vocab)] = new_token

            # Merge the best pair in all words, updating their frequencies.
            new_word_freq: WordCounts = Counter()

            for word, freq in word_freq.items():
                merged_word = self._merge_word(word, best_pair)
                new_word_freq[merged_word] += freq

            word_freq = new_word_freq

        return vocab, merges
