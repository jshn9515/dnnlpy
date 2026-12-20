"""Byte-pair encoding (BPE) tokenizer.

This is a straightforward, unoptimized implementation of byte-level BPE as described by
Sennrich et al. (2016).
"""

from __future__ import annotations

import json
import os
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from itertools import chain, pairwise
from typing import Self, TypedDict, override

import regex as re

from ..base import Tokenizer, Trainer
from .utils import (
    GPT2_PATTERN,
    bytes_to_unicode as b2u,
    unicode_to_bytes as u2b,
    word_to_tokens,
)

type Pair = tuple[bytes, bytes]
type Word = tuple[bytes, ...]
type PairCounts = Counter[Pair]
type WordCounts = Counter[Word]
type Vocab = dict[int, bytes]
type Merges = list[Pair]

__all__ = [
    'BPEModel',
    'BPETokenizer',
    'BPETrainer',
]


class BPEModel(TypedDict):
    """Fields in the serialized BPE tokenizer model.

    Attributes:
        version (str): The tokenizer version.
        vocab (dict[str, str]): Mapping from token IDs to token bytes, stored as
            strings using the GPT-2 byte-to-Unicode mapping.
        merges (list[list[str]]): Token pairs in the order they were learned, stored
            as strings using the GPT-2 byte-to-Unicode mapping.
        special_tokens (list[str]): Special tokens in the vocabulary.
        ignore_case (bool): Whether the GPT-2 pattern was matched case-insensitively.
    """

    version: str
    vocab: dict[str, str]
    merges: list[list[str]]
    special_tokens: list[str]
    ignore_case: bool


class BPETokenizer(Tokenizer):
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
        self.vocab = dict(vocab)
        self.merges = list(merges)
        self.special_tokens = list(dict.fromkeys(special_tokens))
        self.special_tokens_set = set(self.special_tokens)
        self.ignore_case = ignore_case

        # If any special token is not already in the vocabulary, add it with a new ID.
        seen = set(self.vocab.values())
        for token in self.special_tokens:
            encoded = token.encode('utf-8')
            if encoded not in seen:
                token_id = max(self.vocab, default=-1) + 1
                self.vocab[token_id] = encoded
                seen.add(encoded)

        self.token_to_id: dict[bytes, int] = {}
        for idx, token in self.vocab.items():
            self.token_to_id.setdefault(token, idx)

        self.id_to_token = self.vocab
        self.merge_ranks = {pair: rank for rank, pair in enumerate(self.merges)}

        if self.special_tokens:
            # Longest first, so a special token that contains another one wins.
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            pattern = '(' + '|'.join(re.escape(token) for token in ordered) + ')'
            self._special_re = re.compile(pattern)
        else:
            self._special_re = None

        if ignore_case:
            self._gpt2_re = re.compile(GPT2_PATTERN, re.IGNORECASE)
        else:
            self._gpt2_re = re.compile(GPT2_PATTERN)

    @override
    def __repr__(self) -> str:
        """Return a description with all settings."""
        return (
            f'{type(self).__name__}('
            f'vocab_size={len(self.vocab)}, '
            f'num_merges={len(self.merges)}, '
            f'special_tokens={self.special_tokens}, '
            f'ignore_case={self.ignore_case}'
            ')'
        )

    @override
    def __str__(self) -> str:
        """Return a short description with the vocabulary size."""
        return f'{type(self).__name__}(vocab_size={len(self.vocab)})'

    def _split_special_tokens(self, text: str) -> Iterable[str]:
        """Split text, keeping each special token as its own piece.

        Args:
            text (str): The input text.

        Yields:
            str: Each piece of text, with special tokens as separate pieces.
        """
        if self._special_re is None:
            yield text
            return

        for piece in self._special_re.split(text):
            if piece:
                yield piece

    def _merge_word(self, word: Word, pair: Pair) -> Word:
        """Merge non-overlapping occurrences of ``pair`` from left to right.

        Args:
            word (Word): The word as a sequence of tokens.
            pair (Pair): The pair to merge.

        Returns:
            Word: The word after merging, scanning left to right.
        """
        merged: list[bytes] = []
        i = 0
        while i < len(word):
            if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
                merged.append(word[i] + word[i + 1])
                i += 2
            else:
                merged.append(word[i])
                i += 1
        return tuple(merged)

    def _encode_word(self, word: str) -> tuple[int, ...]:
        """Encode one pre-token by applying the merges in learned order.

        Args:
            word (str): The pre-token to encode.

        Returns:
            tuple[int, ...]: The token IDs for the pre-token.
        """
        tokens = word_to_tokens(word)

        while len(tokens) > 1:
            # Find all pairs of adjacent tokens that are in the merge list, along with
            # their ranks and indices.
            ranked = [
                (self.merge_ranks[pair], idx)
                for idx, pair in enumerate(pairwise(tokens))
                if pair in self.merge_ranks
            ]
            if not ranked:
                break

            # Pick the pair with the lowest rank (highest priority).
            _, idx = min(ranked)
            pair = (tokens[idx], tokens[idx + 1])

            # Merge the pair in the tokens list.
            tokens = self._merge_word(tuple(tokens), pair)

        return tuple(self.token_to_id[token] for token in tokens)

    @override
    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs.

        Args:
            text (str): The input text.

        Returns:
            list[int]: The token IDs for the text.

        Examples:
            >>> from dnnlpy.tokenizers import BPETokenizer
            >>> tokenizer = BPETokenizer({0: b'a', 1: b'b', 2: b'ab'}, [(b'a', b'b')])
            >>> tokenizer.encode('abab')
            [2, 2]
        """
        ids: list[int] = []

        for piece in self._split_special_tokens(text):
            # If the piece is a special token, look it up directly in the vocabulary.
            if piece in self.special_tokens_set:
                encoded = piece.encode('utf-8')
                ids.append(self.token_to_id[encoded])
                continue

            # Otherwise, apply the GPT-2 pre-tokenization pattern to the piece and
            # encode each match.
            for word in self._gpt2_re.findall(piece):
                ids.extend(self._encode_word(word))

        return ids

    @override
    def encode_batch(self, texts: Iterable[str]) -> list[list[int]]:
        """Encode each text independently and return the results in input order.

        Args:
            texts (Iterable[str]): The input texts.

        Returns:
            list[list[int]]: The token IDs for each text.

        Examples:
            >>> from dnnlpy.tokenizers import BPETokenizer
            >>> vocab = {0: b'a', 1: b'b', 2: b'ab'}
            >>> tokenizer = BPETokenizer(vocab, [(b'a', b'b')])
            >>> tokenizer.encode_batch(['ab', 'ba'])
            [[2], [1, 0]]
        """
        return [self.encode(text) for text in texts]

    @override
    def decode(self, token_ids: Iterable[int]) -> str:
        """Decode token IDs into text.

        Invalid UTF-8 byte sequences are replaced with ``U+FFFD``.

        Args:
            token_ids (Iterable[int]): The token IDs to decode.

        Returns:
            str: The decoded text.

        Raises:
            KeyError: If a token ID is missing from the vocabulary.

        Examples:
            >>> from dnnlpy.tokenizers import BPETokenizer
            >>> tokenizer = BPETokenizer({0: b'a', 1: b'b', 2: b'ab'}, [(b'a', b'b')])
            >>> tokenizer.decode([2, 0])
            'aba'
        """
        texts = b''.join(self.vocab[token_id] for token_id in token_ids)
        return texts.decode('utf-8', errors='replace')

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

    @override
    def save(self, path: str | os.PathLike[str]) -> None:
        """Save the tokenizer to a JSON file.

        Token bytes are stored as strings using the GPT-2 byte-to-Unicode mapping, which
        gives every byte a printable character. For example, ``b' low'`` is stored as
        ``'Ġlow'``.

        Args:
            path (str | os.PathLike[str]): Path to the tokenizer JSON file.

        Examples:
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from dnnlpy.tokenizers import BPETokenizer
            >>> tokenizer = BPETokenizer({0: b'a'}, [])
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / 'bpe.json'
            ...     tokenizer.save(path)
            ...     path.is_file()
            True
        """
        data: BPEModel = {
            'version': '1.0',
            'vocab': {str(idx): b2u(token) for idx, token in self.vocab.items()},
            'merges': [[b2u(a), b2u(b)] for a, b in self.merges],
            'special_tokens': self.special_tokens,
            'ignore_case': self.ignore_case,
        }
        with open(path, 'w', encoding='utf-8') as fp:
            json.dump(data, fp, ensure_ascii=False, indent=2)

    @override
    @classmethod
    def load(cls, path: str | os.PathLike[str]) -> Self:
        """Load a tokenizer saved with :meth:`save`.

        Args:
            path (str | os.PathLike[str]): Path to the tokenizer JSON file.

        Returns:
            Self: The loaded tokenizer.

        Raises:
            RuntimeError: If the saved tokenizer version is unsupported.

        Examples:
            >>> from pathlib import Path
            >>> from tempfile import TemporaryDirectory
            >>> from dnnlpy.tokenizers import BPETokenizer
            >>> tokenizer = BPETokenizer({0: b'a'}, [])
            >>> with TemporaryDirectory() as directory:
            ...     path = Path(directory) / 'bpe.json'
            ...     tokenizer.save(path)
            ...     loaded = BPETokenizer.load(path)
            >>> loaded.encode('a')
            [0]
        """
        with open(path, encoding='utf-8') as fp:
            data: BPEModel = json.load(fp)

        version = data.get('version')
        if version != '1.0':
            raise RuntimeError(f'Unsupported tokenizer version: {version!r}.')

        vocab = {int(idx): u2b(token) for idx, token in data['vocab'].items()}
        merges = [(u2b(a), u2b(b)) for a, b in data['merges']]
        special_tokens = data.get('special_tokens', [])
        ignore_case = data.get('ignore_case', False)

        return cls(
            vocab,
            merges,
            special_tokens=special_tokens,
            ignore_case=ignore_case,
        )


class BPETrainer(Trainer):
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
        self.vocab_size = vocab_size
        self.special_tokens = list(dict.fromkeys(special_tokens))
        self.ignore_case = ignore_case

        min_vocab_size = len(self.special_tokens) + 256
        if vocab_size < min_vocab_size:
            raise ValueError(
                f'`vocab_size` must be at least {min_vocab_size} (special tokens '
                f'+ 256 byte values), got {vocab_size}.'
            )

        if self.special_tokens:
            # Longest first, so a special token that contains another one wins.
            ordered = sorted(self.special_tokens, key=len, reverse=True)
            pattern = '|'.join(map(re.escape, ordered))
            self._special_re = re.compile(pattern)
        else:
            self._special_re = None

        if ignore_case:
            self._gpt2_re = re.compile(GPT2_PATTERN, re.IGNORECASE)
        else:
            self._gpt2_re = re.compile(GPT2_PATTERN)

    @override
    def __repr__(self) -> str:
        """Return a description with all settings."""
        return (
            f'{type(self).__name__}('
            f'vocab_size={self.vocab_size}, '
            f'special_tokens={self.special_tokens}, '
            f'ignore_case={self.ignore_case}'
            ')'
        )

    @override
    def __str__(self) -> str:
        """Return a short description with the vocabulary size."""
        return f'{type(self).__name__}(vocab_size={self.vocab_size})'

    def _init_vocab(self) -> Vocab:
        """Assign initial IDs to special tokens followed by the byte alphabet."""
        special_tokens = (token.encode('utf-8') for token in self.special_tokens)
        initial_alphabet = (bytes([b]) for b in range(256))

        tokens = chain(special_tokens, initial_alphabet)
        return dict(enumerate(tokens))

    def _iter_batches(
        self,
        iterator: Iterable[str | Sequence[str]],
    ) -> Iterator[Sequence[str]]:
        """Batch the input texts, yielding tuples of texts.

        Args:
            iterator (Iterable[str | Sequence[str]]): Texts or batches of texts.

        Returns:
            Iterator[Sequence[str]]: The batches of texts.

        Raises:
            TypeError: If ``iterator`` is a single string.
        """
        if isinstance(iterator, str):
            raise TypeError('Expected an iterator of texts, got str.')

        for item in iterator:
            if isinstance(item, str):
                yield (item,)
            else:
                yield tuple(item)

    def _iter_words(self, texts: Sequence[str]) -> Iterator[str]:
        """Iterate over GPT-2 pre-tokens in a batch, skipping special tokens.

        Args:
            texts (Sequence[str]): The input texts.

        Returns:
            Iterator[str]: The pre-tokens in input order.
        """
        pieces: Iterable[str] = texts

        if self._special_re is not None:
            pieces = chain.from_iterable(map(self._special_re.split, texts))

        return chain.from_iterable(map(self._gpt2_re.findall, pieces))

    @override
    def pretokenize(self, iterator: Iterable[str | Sequence[str]]) -> WordCounts:
        """Count GPT-2 pre-tokens in the input texts.

        Each text is split at special tokens, which are excluded from the counts. Each
        pre-token is represented as a tuple of single-byte UTF-8 tokens.

        Args:
            iterator (Iterable[str | Sequence[str]]): Texts or batches of texts.

        Returns:
            WordCounts: The frequency of each pre-token.

        Raises:
            TypeError: If ``iterator`` is a single string.
        """
        word_freq: WordCounts = Counter()

        for batch in self._iter_batches(iterator):
            for word in self._iter_words(batch):
                word_freq[word_to_tokens(word)] += 1

        return word_freq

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

    def _merge_word(self, word: Word, pair: Pair) -> Word:
        """Merge non-overlapping occurrences of ``pair`` from left to right.

        Args:
            word (Word): The word as a sequence of tokens.
            pair (Pair): The pair to merge.

        Returns:
            Word: The word after merging, scanning left to right.
        """
        merged: list[bytes] = []
        i = 0
        while i < len(word):
            if i + 1 < len(word) and (word[i], word[i + 1]) == pair:
                merged.append(word[i] + word[i + 1])
                i += 2
            else:
                merged.append(word[i])
                i += 1
        return tuple(merged)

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
