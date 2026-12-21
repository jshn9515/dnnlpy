import json
import threading
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
import regex as re
from pytest import MonkeyPatch

from dnnlpy import parallel
from dnnlpy.tokenizers import (
    BPETokenizer,
    BPETrainer,
    FastBPETokenizer,
    FastBPETrainer,
)
from dnnlpy.tokenizers.bpe import fast_bpe

type Pair = tuple[bytes, bytes]
type Word = tuple[bytes, ...]
type Vocab = dict[int, bytes]
type Merges = list[Pair]
type Patten = tuple[re.Pattern[str], re.Pattern[str]]
type Record = tuple[int, re.Pattern[str], re.Pattern[str]]

CORPUS = [
    'low low low low low',
    'lower lower widest widest widest',
    'newest newest newest newest newest newest',
]
# One document per word, so no word starts with a space.
WORDS = [word for text in CORPUS for word in text.split()]
SPECIAL = ['<|endoftext|>']


@pytest.fixture(params=[BPETrainer, FastBPETrainer], ids=['bpe', 'fast-bpe'])
def trainer_cls(request: pytest.FixtureRequest) -> Callable[..., BPETrainer]:
    if request.param is FastBPETrainer:
        return partial(FastBPETrainer, num_workers=1)
    return BPETrainer


@pytest.fixture(params=[BPETokenizer, FastBPETokenizer], ids=['bpe', 'fast-bpe'])
def tokenizer_cls(request: pytest.FixtureRequest) -> type[BPETokenizer]:
    return request.param


@pytest.fixture
def tokenizer(tokenizer_cls: type[BPETokenizer]) -> BPETokenizer:
    if tokenizer_cls is FastBPETokenizer:
        return FastBPETokenizer.train_from_iterator(
            [CORPUS], 257 + 6, SPECIAL, ignore_case=True, num_workers=1
        )
    return tokenizer_cls.train_from_iterator(
        [CORPUS], 257 + 6, SPECIAL, ignore_case=True
    )


def _as_strings(merges: Merges) -> list[str]:
    return [f'{a.decode()} {b.decode()}' for a, b in merges]


def test_pretokenize_counts(trainer_cls: Callable[..., BPETrainer]) -> None:
    words = trainer_cls(300, SPECIAL).pretokenize([CORPUS])
    expected = {
        (b'l', b'o', b'w'): 1,
        (b' ', b'l', b'o', b'w'): 4,
        (b'l', b'o', b'w', b'e', b'r'): 1,
        (b' ', b'l', b'o', b'w', b'e', b'r'): 1,
        (b' ', b'w', b'i', b'd', b'e', b's', b't'): 3,
        (b'n', b'e', b'w', b'e', b's', b't'): 1,
        (b' ', b'n', b'e', b'w', b'e', b's', b't'): 5,
    }
    assert words == expected


def test_full_merge_sequence(trainer_cls: Callable[..., BPETrainer]) -> None:
    _, merges = trainer_cls(1000, SPECIAL).train_from_iterator(WORDS)
    expected = [
        's t', 'e st', 'o w', 'l ow', 'w est', 'n e', 'ne west', 'w i',
        'wi d', 'wid est', 'low e', 'lowe r',
    ]  # fmt: skip
    assert _as_strings(merges) == expected


def test_six_merges_vocab(trainer_cls: Callable[..., BPETrainer]) -> None:
    trainer = trainer_cls(257 + 6, SPECIAL)
    vocab, merges = trainer.train_from_iterator(WORDS)
    expected = [b'st', b'est', b'ow', b'low', b'west', b'ne']

    assert len(merges) == 6
    assert vocab[0] == b'<|endoftext|>'
    assert [vocab[i] for i in range(1, 257)] == [bytes([b]) for b in range(256)]
    assert [vocab[i] for i in range(257, 263)] == expected


def test_special_tokens_excluded_from_merges(
    trainer_cls: Callable[..., BPETrainer],
) -> None:
    words = trainer_cls(300, SPECIAL).pretokenize(['ab<|endoftext|>ab'])
    assert words == {(b'a', b'b'): 2}


def test_vocab_size_too_small(trainer_cls: Callable[..., BPETrainer]) -> None:
    with pytest.raises(ValueError):
        trainer_cls(256, SPECIAL)


@pytest.mark.parametrize('method', ['pretokenize', 'train_from_iterator'])
def test_trainer_rejects_single_string(
    trainer_cls: Callable[..., BPETrainer], method: str
) -> None:
    trainer = trainer_cls(300)
    with pytest.raises(TypeError, match='Expected an iterator of texts'):
        getattr(trainer, method)('ab')


def test_tokenizer_encode_example(tokenizer: BPETokenizer) -> None:
    actual = [tokenizer.vocab[i] for i in tokenizer.encode('newest')]
    expected = [b'ne', b'west']
    assert actual == expected


def test_tokenizer_encode_batch(tokenizer: BPETokenizer) -> None:
    single = [tokenizer.encode(text) for text in CORPUS]
    batched = tokenizer.encode_batch(iter(CORPUS))
    assert single == batched


@pytest.mark.parametrize(
    'num_workers', [None, 1, 2], ids=['automatic', 'single', 'multiple']
)
@pytest.mark.filterwarnings('ignore:.*Global Interpreter Lock:UserWarning')
def test_fast_bpe_trainer_worker_count(num_workers: int | None) -> None:
    trainer = FastBPETrainer(257, num_workers=num_workers)
    assert trainer.num_workers == parallel.get_num_workers(num_workers)


def test_fast_bpe_tokenizer_has_no_worker_count() -> None:
    # The worker count is chosen per `encode_batch` call, not stored on the tokenizer.
    with pytest.raises(TypeError, match='num_workers'):
        FastBPETokenizer({0: b'a'}, [], num_workers=1)  # type: ignore[call-arg]

    tokenizer = FastBPETokenizer.train_from_iterator(['ab'], 257, num_workers=1)
    assert not hasattr(tokenizer, 'num_workers')


@pytest.mark.parametrize('num_workers', [0, -1])
def test_fast_bpe_rejects_invalid_worker_count(num_workers: int) -> None:
    with pytest.raises(ValueError, match='at least 1'):
        FastBPETrainer(257, num_workers=num_workers)

    with pytest.raises(ValueError, match='at least 1'):
        FastBPETokenizer.train_from_iterator(['ab'], 257, num_workers=num_workers)


@pytest.mark.parametrize('legacy', [False, True], ids=['native', 'legacy'])
def test_fast_bpe_tokenizer_train_with_multiple_workers(
    monkeypatch: MonkeyPatch, legacy: bool
) -> None:
    monkeypatch.setattr(fast_bpe, 'has_gil', lambda: True)
    if legacy:
        monkeypatch.setattr(fast_bpe, 'sys', SimpleNamespace(version_info=(3, 13)))

    texts = [CORPUS[:2], CORPUS[2] + SPECIAL[0]] * 5
    expected = BPETokenizer.train_from_iterator(iter(texts), 263, SPECIAL)

    with pytest.warns(UserWarning, match='Global Interpreter Lock'):
        tokenizer = FastBPETokenizer.train_from_iterator(
            iter(texts), 263, SPECIAL, num_workers=2
        )

    assert tokenizer.vocab == expected.vocab
    assert tokenizer.merges == expected.merges


@pytest.mark.parametrize('ignore_case', [False, True], ids=['cased', 'ignore-case'])
@pytest.mark.filterwarnings('ignore:.*Global Interpreter Lock:UserWarning')
def test_fast_bpe_trainer_threads_use_own_patterns(
    monkeypatch: MonkeyPatch, ignore_case: bool
) -> None:
    num_workers = 4
    monkeypatch.setattr(fast_bpe, 'has_gil', lambda: False)
    trainer = FastBPETrainer(300, SPECIAL, ignore_case, num_workers=num_workers)

    assert trainer._gpt2_re is not None
    assert trainer._special_re is not None

    # Each worker blocks on its first batch until all workers have one, so every
    # worker thread is running at once and takes part in the count.
    barrier = threading.Barrier(num_workers)
    first_call = threading.local()
    lock = threading.Lock()

    records: list[Record] = []
    count_words = trainer._count_words

    def recording_count_words(texts: Sequence[str]) -> Counter[str]:
        if not getattr(first_call, 'done', False):
            first_call.done = True
            barrier.wait(timeout=10)

        gpt2_re = trainer._get_pattern(trainer._gpt2_re)
        special_re = trainer._get_pattern(trainer._special_re)

        with lock:
            if gpt2_re is not None and special_re is not None:
                records.append((threading.get_ident(), gpt2_re, special_re))

        return count_words(texts)

    monkeypatch.setattr(trainer, '_count_words', recording_count_words)

    batches = [[*CORPUS, f'low{SPECIAL[0]}NEWEST widest']] * (num_workers * 5)
    counts = trainer.pretokenize(iter(batches))

    # The threaded counts match a single-threaded count.
    single = FastBPETrainer(300, SPECIAL, ignore_case, num_workers=1)
    assert counts == single.pretokenize(iter(batches))

    patterns: dict[int, Patten] = {}
    for ident, gpt2_re, special_re in records:
        # A thread reuses its own patterns for every batch it counts.
        patterns.setdefault(ident, (gpt2_re, special_re))
        assert patterns[ident][0] is gpt2_re
        assert patterns[ident][1] is special_re

    assert len(records) == len(batches)
    assert len(patterns) == num_workers
    assert threading.get_ident() not in patterns

    for source in (trainer._gpt2_re, trainer._special_re):
        compiled = []
        for pair in patterns.values():
            for p in pair:
                if p.pattern == source.pattern:
                    compiled.append(p)

        # No thread shares the source pattern or another thread's pattern.
        assert len(compiled) == num_workers
        assert len({id(p) for p in compiled}) == num_workers
        assert all(p is not source for p in compiled)
        assert all(p.flags == source.flags for p in compiled)


def test_fast_bpe_tokenizer_encode_batch_defaults_to_single_thread(
    monkeypatch: MonkeyPatch,
) -> None:
    # By default, encoding runs on the calling thread: it must not start a thread
    # pool or warn about the GIL, even when the GIL is enabled.
    def no_thread_pool(*args: object, **kwargs: object) -> None:
        raise AssertionError('`encode_batch` must not start a thread pool.')

    monkeypatch.setattr(fast_bpe, 'ThreadPoolExecutor', no_thread_pool)
    monkeypatch.setattr(fast_bpe, 'has_gil', lambda: True)
    vocab = {0: b'a', 1: b'b', 2: b'ab'}
    tokenizer = FastBPETokenizer(vocab, [(b'a', b'b')])

    with warnings.catch_warnings():
        warnings.simplefilter('error')
        encoded = tokenizer.encode_batch(iter(['ba', 'ab', '']))

    assert encoded == [[1, 0], [2], []]


@pytest.mark.parametrize('cache_size', [0, 1, 65536])
def test_fast_bpe_tokenizer_cache_size_matches_uncached(cache_size: int) -> None:
    reference = BPETokenizer.train_from_iterator(
        [CORPUS], 257 + 6, SPECIAL, ignore_case=True
    )
    tokenizer = FastBPETokenizer(
        reference.vocab,
        reference.merges,
        reference.special_tokens,
        ignore_case=True,
        cache_size=cache_size,
    )
    texts = [*CORPUS, 'low newest<|endoftext|>widest', 'NEWEST Low', '']

    # Encode twice so the second pass reads from the cache when there is one.
    assert tokenizer.encode_batch(texts) == reference.encode_batch(texts)
    assert tokenizer.encode_batch(texts) == reference.encode_batch(texts)

    assert tokenizer.cache_size == cache_size
    assert tokenizer._encode_word_cached.cache_info().currsize <= cache_size


def test_fast_bpe_tokenizer_rejects_negative_cache_size() -> None:
    with pytest.raises(ValueError, match='non-negative'):
        FastBPETokenizer({0: b'a'}, [], cache_size=-1)

    with pytest.raises(ValueError, match='non-negative'):
        FastBPETokenizer.train_from_iterator(['ab'], 257, num_workers=1, cache_size=-1)


def test_fast_bpe_tokenizer_clear_cache() -> None:
    tokenizer = FastBPETokenizer({0: b'a'}, [])
    assert tokenizer.encode('a') == [0]
    assert tokenizer._encode_word_cached.cache_info().currsize == 1

    tokenizer.clear_cache()

    assert tokenizer._encode_word_cached.cache_info().currsize == 0
    assert tokenizer.encode('a') == [0]


def test_tokenizer_roundtrip(tokenizer: BPETokenizer) -> None:
    text = 'low  lower\n\tnewest<|endoftext|>héllo 你好 <|endoftext|>'
    ids = tokenizer.encode(text)
    assert tokenizer.decode(iter(ids)) == text
    assert ids.count(tokenizer.token_to_id[b'<|endoftext|>']) == 2


def test_tokenizer_overlapping_special_tokens(
    tokenizer_cls: type[BPETokenizer],
) -> None:
    vocab = {i: bytes([i]) for i in range(256)}
    tok = tokenizer_cls(vocab, [], ['<a>', '<a><a>'])
    ids = tok.encode('x<a><a>y<a>')
    assert [tok.vocab[i] for i in ids] == [b'x', b'<a><a>', b'y', b'<a>']


@pytest.mark.parametrize('loader_cls', [BPETokenizer, FastBPETokenizer])
def test_tokenizer_save_load(
    tokenizer: BPETokenizer, loader_cls: type[BPETokenizer], tmp_path: Path
) -> None:
    path = tmp_path / 'bpe.json'
    tokenizer.save(path)
    loaded = loader_cls.load(path)

    assert type(loaded) is loader_cls
    assert loaded.vocab == tokenizer.vocab
    assert loaded.merges == tokenizer.merges
    assert loaded.special_tokens == tokenizer.special_tokens
    assert loaded.ignore_case is True
    assert [loaded.encode(text) for text in CORPUS] == tokenizer.encode_batch(CORPUS)


def test_tokenizer_save_uses_gpt2_unicode(
    tokenizer_cls: type[BPETokenizer], tmp_path: Path
) -> None:
    # The vocabulary has every single byte, including ones that are invalid UTF-8.
    vocab = {i: bytes([i]) for i in range(256)}
    vocab |= {256: b' l', 257: b'\xe4\xbd', 258: b'\xe4\xbd\xa0'}
    merges = [(b' ', b'l'), (b'\xe4', b'\xbd'), (b'\xe4\xbd', b'\xa0')]
    tokenizer = tokenizer_cls(vocab, merges, ['<|end of text|>'])
    path = tmp_path / 'bpe.json'
    tokenizer.save(path)

    data = json.loads(path.read_text(encoding='utf-8'))
    assert data['vocab']['10'] == 'Ċ'
    assert data['vocab']['256'] == 'Ġl'
    assert data['vocab']['258'] == 'ä½ł'
    assert data['merges'] == [['Ġ', 'l'], ['ä', '½'], ['ä½', 'ł']]
    assert data['special_tokens'] == ['<|end of text|>']

    loaded = tokenizer_cls.load(path)
    assert loaded.vocab == tokenizer.vocab
    assert loaded.merges == tokenizer.merges
    assert loaded.encode(' l你<|end of text|>') == [256, 258, 259]


def test_tokenizer_repr_and_str() -> None:
    vocab = {0: b'a', 1: b'b', 2: b'ab'}
    merges = [(b'a', b'b')]

    tokenizer = BPETokenizer(vocab, merges, SPECIAL)
    assert repr(tokenizer) == (
        'BPETokenizer(vocab_size=4, num_merges=1, '
        "special_tokens=['<|endoftext|>'], ignore_case=False)"
    )
    assert str(tokenizer) == 'BPETokenizer(vocab_size=4)'

    fast = FastBPETokenizer(vocab, merges, ignore_case=True, cache_size=8)
    assert repr(fast) == (
        'FastBPETokenizer(vocab_size=3, num_merges=1, '
        'special_tokens=[], ignore_case=True, cache_size=8)'
    )
    assert str(fast) == 'FastBPETokenizer(vocab_size=3)'


def test_trainer_repr_and_str() -> None:
    trainer = BPETrainer(300, SPECIAL)
    assert repr(trainer) == (
        "BPETrainer(vocab_size=300, special_tokens=['<|endoftext|>'], "
        'ignore_case=False)'
    )
    assert str(trainer) == 'BPETrainer(vocab_size=300)'

    fast = FastBPETrainer(300, ignore_case=True, num_workers=1)
    assert repr(fast) == (
        'FastBPETrainer(vocab_size=300, special_tokens=[], ignore_case=True, '
        'num_workers=1)'
    )
    assert str(fast) == 'FastBPETrainer(vocab_size=300)'


@pytest.mark.parametrize('special_tokens', [[], SPECIAL])
def test_fast_bpe_tokenizer_encode_batch_with_multiple_workers(
    monkeypatch: MonkeyPatch, special_tokens: list[str]
) -> None:
    monkeypatch.setattr(fast_bpe, 'has_gil', lambda: False)
    tokenizer = FastBPETokenizer.train_from_iterator(
        CORPUS, 270, special_tokens, num_workers=1
    )
    texts = [f'{word} {i}{SPECIAL[0]}' for i in range(20) for word in WORDS] + ['']
    expected = [tokenizer.encode(text) for text in texts]

    for num_workers in (2, 4, None):
        actual = tokenizer.encode_batch(iter(texts), num_workers, chunk_size=3)
        assert actual == expected

    assert tokenizer.encode_batch([], num_workers=2) == []

    # Workers share no lookup tables, patterns or caches. `clear_cache` drops them.
    workers = [
        *tokenizer._idle_workers,
        tokenizer._create_worker(),
        tokenizer._create_worker(),
    ]
    for attr in ('merge_ranks', 'token_to_id', '_gpt2_re', '_encode_word_cached'):
        objects = [getattr(worker, attr) for worker in [tokenizer, *workers]]
        assert len(set(map(id, objects))) == len(objects)

    tokenizer.clear_cache()
    assert tokenizer._idle_workers == []


@pytest.mark.parametrize('chunk_size', [0, -1])
def test_fast_bpe_rejects_invalid_chunk_size(chunk_size: int) -> None:
    with pytest.raises(ValueError, match='chunk_size'):
        FastBPETokenizer({0: b'a'}, []).encode_batch(['a'], chunk_size=chunk_size)


def test_fast_bpe_tokenizer_encode_batch_warns_if_gil_enabled(
    monkeypatch: MonkeyPatch,
) -> None:
    monkeypatch.setattr(fast_bpe, 'has_gil', lambda: True)
    tokenizer = FastBPETokenizer({0: b'a'}, [])
    with pytest.warns(UserWarning, match='Global Interpreter Lock'):
        assert tokenizer.encode_batch(['a', 'aa'], num_workers=2) == [[0], [0, 0]]


@pytest.mark.parametrize('num_workers', [0, -1])
def test_fast_bpe_tokenizer_encode_batch_rejects_invalid_worker_count(
    num_workers: int,
) -> None:
    with pytest.raises(ValueError, match='num_workers'):
        tokenizer = FastBPETokenizer({0: b'a'}, [])
        tokenizer.encode_batch(['a'], num_workers=num_workers)
