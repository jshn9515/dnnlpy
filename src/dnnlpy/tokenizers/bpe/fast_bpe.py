"""Byte-level BPE with threaded training and cached, threaded encoding."""

from __future__ import annotations

import copy
import heapq
import sys
import threading
import warnings
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Executor, Future, ThreadPoolExecutor
from functools import lru_cache, partial
from itertools import batched, chain, pairwise
from typing import Self, overload, override

import regex as re

from ...parallel import get_num_workers, has_gil
from .bpe import BPETokenizer, BPETrainer
from .utils import word_to_tokens

type Pair = tuple[bytes, bytes]
type Word = tuple[bytes, ...]
type PairCounts = Counter[Pair]
type WordCounts = Counter[Word]
type Vocab = dict[int, bytes]
type Merges = list[Pair]

__all__ = [
    'FastBPETokenizer',
    'FastBPETrainer',
]


def _warn_if_gil_enabled() -> None:
    """Warn if the current Python interpreter has a Global Interpreter Lock (GIL)."""
    if has_gil():
        warnings.warn(
            'The current Python interpreter has a Global Interpreter Lock (GIL). '
            'Using multiple threads may not improve performance. '
            'Consider using a free-threaded Python or setting `num_workers=1`.',
            UserWarning,
            stacklevel=2,
        )


# TODO: Remove this function when Python 3.14 is the minimum supported version.
def _buffered_map[T, R](
    executor: Executor,
    func: Callable[[T], R],
    values: Iterable[T],
    buffersize: int,
) -> Iterator[R]:
    """Map in input order while keeping at most ``buffersize`` pending futures.

    This function is used on Python < 3.14, where ``Executor.map`` does not support the
    ``buffersize`` argument.
    """
    from collections import deque

    if buffersize < 1:
        raise ValueError('`buffer_size` must be at least 1.')

    it = iter(values)
    pending: deque[Future[R]] = deque()

    for _ in range(buffersize):
        try:
            value = next(it)
        except StopIteration:
            break
        pending.append(executor.submit(func, value))

    while pending:
        future = pending.popleft()
        yield future.result()
        try:
            value = next(it)
        except StopIteration:
            continue
        pending.append(executor.submit(func, value))


class FastBPETokenizer(BPETokenizer):
    """A byte-level BPE tokenizer with cached pre-token encoding.

    This tokenizer uses the merge algorithm from
    :class:`~dnnlpy.tokenizers.BPETokenizer` and caches the token IDs of each pre-token
    in a least recently used (LRU) cache. A cache hit skips the merge loop. By default,
    :meth:`encode_batch` runs on the calling thread and shares the cache with
    :meth:`encode`.

    With multiple workers, :meth:`encode_batch` splits the texts into chunks and encodes
    them on a thread pool. Each worker has its own compiled patterns, lookup tables and
    LRU cache, and idle workers are reused across calls. Call :meth:`clear_cache` to
    clear the main cache and discard idle workers.

    .. note::

        :meth:`train_from_iterator` uses all available logical CPUs by default, while
        :meth:`encode_batch` defaults to a single worker. With the Global Interpreter
        Lock (GIL) enabled, both methods warn if more than one worker is used. Pass
        ``num_workers=1`` to avoid threading overhead. Encoding still benefits from
        caching when using a single worker.

    Args:
        vocab (Vocab): Mapping from token IDs to token bytes.
        merges (Merges): Token pairs in the order they were learned.
        special_tokens (Iterable[str], optional): Special tokens to add to the
            vocabulary. Defaults to no special tokens.
        ignore_case (bool, optional): Whether to match the GPT-2 pattern
            case-insensitively. Defaults to ``False``.
        cache_size (int, optional): Maximum number of pre-tokens in each LRU cache.
            Set to zero to disable caching. Defaults to 65536.

    Raises:
        ValueError: If ``cache_size`` is negative.

    Examples:
        >>> vocab = {0: b'a', 1: b'b', 2: b'ab'}
        >>> tokenizer = FastBPETokenizer(vocab, [(b'a', b'b')])
        >>> tokenizer.encode('ab')
        [2]
    """

    def __init__(
        self,
        vocab: Vocab,
        merges: Merges,
        special_tokens: Iterable[str] = (),
        ignore_case: bool = False,
        cache_size: int = 65536,
    ) -> None:
        super().__init__(
            vocab,
            merges,
            special_tokens=special_tokens,
            ignore_case=ignore_case,
        )
        if cache_size < 0:
            raise ValueError('`cache_size` must be non-negative.')

        self.cache_size = cache_size
        self._encode_word_cached = lru_cache(cache_size)(super()._encode_word)

        # Idle copies of this tokenizer, each used by one worker thread at a time.
        self._idle_workers: list[Self] = []

    @override
    def __repr__(self) -> str:
        """Return a description with all settings."""
        return (
            f'{type(self).__name__}('
            f'vocab_size={len(self.vocab)}, '
            f'num_merges={len(self.merges)}, '
            f'special_tokens={self.special_tokens}, '
            f'ignore_case={self.ignore_case}, '
            f'cache_size={self.cache_size}'
            ')'
        )

    def _create_worker(self) -> Self:
        """Create a copy with its own patterns, lookup tables and cache for one thread.

        Separate lookup tables reduce contention on free-threaded Python. The
        shallow copies share the original keys and values.
        """
        worker = copy.copy(self)
        worker.merge_ranks = dict(self.merge_ranks)
        worker.token_to_id = dict(self.token_to_id)

        if self._special_re is not None:
            worker._special_re = re.compile(
                self._special_re.pattern,
                flags=self._special_re.flags,
                cache_pattern=False,
            )
        worker._gpt2_re = re.compile(
            self._gpt2_re.pattern,
            flags=self._gpt2_re.flags,
            cache_pattern=False,
        )

        worker._encode_word_cached = lru_cache(self.cache_size)(
            partial(BPETokenizer._encode_word, worker)
        )
        worker._idle_workers = []
        return worker

    def _encode_chunk(self, texts: Sequence[str]) -> list[list[int]]:
        """Encode a chunk of texts on the calling worker thread."""
        try:
            worker = self._idle_workers.pop()
        except IndexError:
            worker = self._create_worker()

        try:
            return [worker.encode(text) for text in texts]
        finally:
            self._idle_workers.append(worker)

    @override
    def _encode_word(self, word: str) -> tuple[int, ...]:
        """Encode a pre-token using the LRU cache.

        Args:
            word (str): The pre-token to encode.

        Returns:
            tuple[int, ...]: The token IDs for the pre-token.
        """
        return self._encode_word_cached(word)

    @override
    def encode_batch(
        self,
        texts: Iterable[str],
        num_workers: int | None = 1,
        chunk_size: int = 256,
    ) -> list[list[int]]:
        """Encode each text independently and return the results in input order.

        Args:
            texts (Iterable[str]): The input texts.
            num_workers (int | None, optional): Number of worker threads to use. Set to
                ``None`` to select the worker count from the available logical CPUs.
                Defaults to 1, which encodes on the calling thread.
            chunk_size (int, optional): Maximum number of texts per worker task. Only
                affects encoding with multiple workers. Defaults to 256.

        Returns:
            list[list[int]]: The token IDs for each text.

        Raises:
            ValueError: If ``num_workers`` or ``chunk_size`` is less than one.

        Warns:
            UserWarning: If multiple threads are used and the GIL is enabled.

        Examples:
            >>> from dnnlpy.tokenizers import FastBPETokenizer
            >>> vocab = {0: b'a', 1: b'b', 2: b'ab'}
            >>> tokenizer = FastBPETokenizer(vocab, [(b'a', b'b')])
            >>> tokenizer.encode_batch(['ab', 'ba'])
            [[2], [1, 0]]
        """
        num_workers = get_num_workers(num_workers)
        if chunk_size < 1:
            raise ValueError('`chunk_size` must be at least 1.')
        if num_workers == 1:
            return super().encode_batch(texts)

        _warn_if_gil_enabled()

        chunks = batched(texts, chunk_size)
        buffersize = 4 * num_workers

        with ThreadPoolExecutor(num_workers) as executor:
            if sys.version_info >= (3, 14):
                results = executor.map(
                    self._encode_chunk,
                    chunks,
                    buffersize=buffersize,
                )
            else:
                results = _buffered_map(
                    executor,
                    self._encode_chunk,
                    chunks,
                    buffersize=buffersize,
                )
            return list(chain.from_iterable(results))

    @override
    @classmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[str | Sequence[str]],
        vocab_size: int,
        special_tokens: Iterable[str] = (),
        ignore_case: bool = False,
        num_workers: int | None = None,
        cache_size: int = 65536,
    ) -> Self:
        """Train a tokenizer with :class:`FastBPETrainer`.

        Args:
            iterator (Iterable[str | Sequence[str]]): Texts or batches of texts.
            vocab_size (int): Maximum vocabulary size, including special tokens and the
                256 single-byte tokens.
            special_tokens (Iterable[str], optional): Special tokens to add to the
                vocabulary. Defaults to no special tokens.
            ignore_case (bool, optional): Whether to match the GPT-2 pattern
                case-insensitively. Defaults to ``False``.
            num_workers (int | None, optional): Number of worker threads to use for
                training. Defaults to ``None`` to select the worker count from the
                available logical CPUs.
            cache_size (int, optional): Maximum number of pre-tokens in each LRU cache.
                Set to zero to disable caching. Defaults to 65536.

        Returns:
            Self: The trained tokenizer.

        Raises:
            TypeError: If ``iterator`` is a single string.
            ValueError: If ``vocab_size`` cannot fit all special tokens and the 256
                single-byte tokens.
            ValueError: If ``num_workers`` is less than one.
            ValueError: If ``cache_size`` is negative.

        Warns:
            UserWarning: If training uses multiple threads and the GIL is enabled.

        Examples:
            >>> tokenizer = FastBPETokenizer.train_from_iterator(
            ...     iter([['ab', 'ab']]), 257, num_workers=1
            ... )
            >>> tokenizer.encode('ab')
            [256]
        """
        trainer = FastBPETrainer(
            vocab_size,
            special_tokens=special_tokens,
            ignore_case=ignore_case,
            num_workers=num_workers,
        )
        vocab, merges = trainer.train_from_iterator(iterator)
        return cls(
            vocab,
            merges,
            special_tokens=trainer.special_tokens,
            ignore_case=trainer.ignore_case,
            cache_size=cache_size,
        )

    def clear_cache(self) -> None:
        """Clear the tokenizer's LRU cache and discard idle workers."""
        self._encode_word_cached.cache_clear()
        self._idle_workers.clear()


class FastBPETrainer(BPETrainer):
    """Train a byte-level BPE vocabulary and merge list.

    The vocabulary is initialized with the special tokens followed by the 256
    single-byte values. Training then repeatedly merges the most frequent pair of
    adjacent tokens, breaking ties by taking the lexicographically greater pair, until
    the vocabulary reaches ``vocab_size`` or no pairs are left.

    Training uses the same GPT-2 pre-tokenization as
    :class:`~dnnlpy.tokenizers.BPETrainer`. It can count pre-tokens across worker
    threads and updates pair frequencies incrementally after each merge.

    .. note::

        A free-threaded Python is recommended for optimal training performance. If the
        Global Interpreter Lock (GIL) is enabled, set ``num_workers=1`` when calling
        :meth:`train_from_iterator()` to avoid performance degradation.

    Args:
        vocab_size (int): Maximum vocabulary size, including special tokens and the
            256 single-byte tokens.
        special_tokens (Iterable[str], optional): Special tokens to add to the
            vocabulary. Defaults to no special tokens.
        ignore_case (bool, optional): Whether to match the GPT-2 pattern
            case-insensitively. Defaults to ``False``.
        num_workers (int | None, optional): Number of worker threads to use. Defaults
            to ``None`` to select the worker count from the available logical CPUs.

    Raises:
        ValueError: If ``vocab_size`` cannot fit all special tokens and the 256
            single-byte tokens.
        ValueError: If ``num_workers`` is less than one.

    Examples:
        >>> trainer = FastBPETrainer(vocab_size=257, num_workers=1)
        >>> vocab, merges = trainer.train_from_iterator(['ab'])
        >>> vocab[256]
        b'ab'
    """

    def __init__(
        self,
        vocab_size: int,
        special_tokens: Iterable[str] = (),
        ignore_case: bool = False,
        num_workers: int | None = None,
    ) -> None:
        super().__init__(
            vocab_size,
            special_tokens=special_tokens,
            ignore_case=ignore_case,
        )
        self.num_workers = get_num_workers(num_workers)
        if self.num_workers > 1:
            _warn_if_gil_enabled()

        self._local = threading.local()

    @override
    def __repr__(self) -> str:
        """Return a description with all settings."""
        return (
            f'{type(self).__name__}('
            f'vocab_size={self.vocab_size}, '
            f'special_tokens={self.special_tokens}, '
            f'ignore_case={self.ignore_case}, '
            f'num_workers={self.num_workers}'
            ')'
        )

    @overload
    def _get_pattern(self, source: None) -> None: ...
    @overload
    def _get_pattern(self, source: re.Pattern[str]) -> re.Pattern[str]: ...
    def _get_pattern(self, source: re.Pattern[str] | None) -> re.Pattern[str] | None:
        """Return the calling thread's compiled regex pattern."""
        if source is None:
            return None

        patterns = getattr(self._local, 'patterns', None)
        if patterns is None:
            patterns = {}
            self._local.patterns = patterns

        if source not in patterns:
            patterns[source] = re.compile(
                source.pattern,
                flags=source.flags,
                cache_pattern=False,
            )

        return patterns[source]

    @override
    def _iter_words(self, texts: Sequence[str]) -> Iterator[str]:
        """Iterate over GPT-2 pre-tokens in a batch, skipping special tokens.

        Args:
            texts (Sequence[str]): The input texts.

        Returns:
            Iterator[str]: The pre-tokens in input order.
        """
        pieces: Iterable[str] = texts
        _special_re = self._get_pattern(self._special_re)
        _gpt2_re = self._get_pattern(self._gpt2_re)

        if _special_re is not None:
            pieces = chain.from_iterable(map(_special_re.split, texts))

        return chain.from_iterable(map(_gpt2_re.findall, pieces))

    def _count_words(self, texts: Sequence[str]) -> Counter[str]:
        """Count GPT-2 pre-tokens in a batch of texts.

        Special tokens are excluded from the counts. Each text is pre-tokenized
        independently.

        Args:
            texts (Sequence[str]): The input texts.

        Returns:
            Counter[str]: The frequency of each pre-token.
        """
        return Counter(self._iter_words(texts))

    @override
    def pretokenize(self, iterator: Iterable[str | Sequence[str]]) -> WordCounts:
        """Count GPT-2 pre-tokens in the input texts.

        Each text is split at special tokens, which are excluded from the counts.
        Each pre-token is represented as a tuple of single-byte UTF-8 tokens.
        With more than one worker, batches are processed using a thread pool.

        Args:
            iterator (Iterable[str | Sequence[str]]): Texts or batches of texts.

        Returns:
            WordCounts: The frequency of each pre-token.

        Raises:
            TypeError: If ``iterator`` is a single string.

        Warns:
            UserWarning: If multiple threads are used and the GIL is enabled.

        Examples:
            >>> trainer = FastBPETrainer(vocab_size=257, num_workers=1)
            >>> trainer.pretokenize(['ab', 'ab'])
            Counter({(b'a', b'b'): 2})
        """
        batches = self._iter_batches(iterator)
        counter: Counter[str] = Counter()

        if self.num_workers == 1:
            for batch in batches:
                counter.update(self._count_words(batch))
        else:
            with ThreadPoolExecutor(self.num_workers) as executor:
                if sys.version_info >= (3, 14):
                    for counts in executor.map(
                        self._count_words,
                        batches,
                        buffersize=4 * self.num_workers,
                    ):
                        counter.update(counts)
                else:
                    for counts in _buffered_map(
                        executor,
                        self._count_words,
                        batches,
                        buffersize=4 * self.num_workers,
                    ):
                        counter.update(counts)

        word_freq = {word_to_tokens(word): count for word, count in counter.items()}
        return Counter(word_freq)

    @override
    def train_from_iterator(
        self,
        iterator: Iterable[str | Sequence[str]],
    ) -> tuple[Vocab, Merges]:
        """Train BPE on an iterator of texts.

        The most frequent adjacent token pair is repeatedly merged until the vocabulary
        reaches ``vocab_size`` or no mergeable pairs remain. Ties are broken by choosing
        the lexicographically greater pair.

        Pair frequencies and the pair-to-words index are updated incrementally after
        each merge.

        Args:
            iterator (Iterable[str | Sequence[str]]): Texts or batches of texts.

        Returns:
            tuple[Vocab, Merges]: The vocabulary and the merges in learned order.

        Raises:
            TypeError: If ``iterator`` is a single string.

        Warns:
            UserWarning: If multiple threads are used and the GIL is enabled.

        Examples:
            >>> trainer = FastBPETrainer(vocab_size=257, num_workers=1)
            >>> vocab, merges = trainer.train_from_iterator(['ab'])
            >>> merges
            [(b'a', b'b')]
        """
        vocab = self._init_vocab()

        word_freq = self.pretokenize(iterator)
        words = list(word_freq)
        freqs = [word_freq[word] for word in words]

        # Weighted frequencies of adjacent token pairs.
        pair_counts: defaultdict[Pair, int] = defaultdict(int)

        # Inverted index mapping each pair to the words containing it.
        pair_words: defaultdict[Pair, set[int]] = defaultdict(set)

        for idx, word in enumerate(words):
            freq = freqs[idx]
            for pair in pairwise(word):
                pair_counts[pair] += freq
                pair_words[pair].add(idx)

        # Max-heap of (count, pair): highest count first, ties go to the
        # lexicographically greater pair, just like max(..., key=(count, pair)).
        heap = [(count, pair) for pair, count in pair_counts.items()]
        heapq.heapify_max(heap)

        merges: Merges = []
        while len(vocab) < self.vocab_size:
            # Discard outdated heap entries using lazy deletion.
            best_pair = None
            while heap:
                count, pair = heapq.heappop_max(heap)
                if pair_counts.get(pair, 0) == count:
                    best_pair = pair
                    break

            if best_pair is None:
                break

            # Assign a new token ID to the merged pair and add it to the vocabulary.
            new_token = best_pair[0] + best_pair[1]
            vocab[len(vocab)] = new_token
            merges.append(best_pair)

            # Only update words containing the selected pair.
            changed: set[Pair] = set()
            for idx in tuple(pair_words[best_pair]):
                old = words[idx]
                new = self._merge_word(old, best_pair)
                freq = freqs[idx]

                old_pairs = list(pairwise(old))
                new_pairs = list(pairwise(new))

                # Remove the old pair frequencies.
                for pair in old_pairs:
                    pair_counts[pair] -= freq

                # Add the new pair frequencies.
                for pair in new_pairs:
                    pair_counts[pair] += freq

                # Remove the word from pairs that disappeared.
                for pair in set(old_pairs).difference(new_pairs):
                    pair_words[pair].discard(idx)

                # Register pairs appearing in the updated word.
                for pair in new_pairs:
                    pair_words[pair].add(idx)

                changed.update(old_pairs)
                changed.update(new_pairs)

                words[idx] = new

            # Push updated frequencies onto the heap. Outdated entries are removed
            # lazily when they reach the top.
            for pair in changed:
                count = pair_counts[pair]
                if count > 0:
                    heapq.heappush_max(heap, (count, pair))
                else:
                    del pair_counts[pair]
                    pair_words.pop(pair, None)

            # Rebuild the heap if too many outdated entries accumulate.
            if len(heap) > 4 * len(pair_counts):
                heap = [(count, pair) for pair, count in pair_counts.items()]
                heapq.heapify_max(heap)

        return vocab, merges
