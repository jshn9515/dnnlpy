import json
import warnings
from collections.abc import Callable
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import pytest
from pytest import MonkeyPatch

from dnnlpy import parallel
from dnnlpy.tokenizers import (
    BPETokenizer,
    BPETokenizerBase,
    BPETrainer,
    BPETrainerBase,
    FastBPETokenizer,
    FastBPETrainer,
)
from dnnlpy.tokenizers.bpe import fast_bpe

type Pair = tuple[bytes, bytes]
type Word = tuple[bytes, ...]
type Vocab = dict[int, bytes]
type Merges = list[Pair]

CORPUS = [
    'low low low low low',
    'lower lower widest widest widest',
    'newest newest newest newest newest newest',
]
# One document per word, so no word starts with a space.
WORDS = [word for text in CORPUS for word in text.split()]
SPECIAL = ['<|endoftext|>']


@pytest.fixture(params=[BPETrainer, FastBPETrainer], ids=['bpe', 'fast-bpe'])
def trainer_cls(request: pytest.FixtureRequest) -> Callable[..., BPETrainerBase]:
    if request.param is FastBPETrainer:
        return partial(FastBPETrainer, num_workers=1)
    return BPETrainer


@pytest.fixture(params=[BPETokenizer, FastBPETokenizer], ids=['bpe', 'fast-bpe'])
def tokenizer_cls(request: pytest.FixtureRequest) -> type[BPETokenizerBase]:
    return request.param


@pytest.fixture
def tokenizer(tokenizer_cls: type[BPETokenizerBase]) -> BPETokenizerBase:
    if tokenizer_cls is FastBPETokenizer:
        return FastBPETokenizer.train_from_iterator(
            [CORPUS], 257 + 6, SPECIAL, ignore_case=True, num_workers=1
        )
    return tokenizer_cls.train_from_iterator(
        [CORPUS], 257 + 6, SPECIAL, ignore_case=True
    )


def _as_strings(merges: Merges) -> list[str]:
    return [f'{a.decode()} {b.decode()}' for a, b in merges]


def test_pretokenize_counts(trainer_cls: Callable[..., BPETrainerBase]) -> None:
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


def test_full_merge_sequence(trainer_cls: Callable[..., BPETrainerBase]) -> None:
    _, merges = trainer_cls(1000, SPECIAL).train_from_iterator(WORDS)
    expected = [
        's t', 'e st', 'o w', 'l ow', 'w est', 'n e', 'ne west', 'w i',
        'wi d', 'wid est', 'low e', 'lowe r',
    ]  # fmt: skip
    assert _as_strings(merges) == expected


def test_six_merges_vocab(trainer_cls: Callable[..., BPETrainerBase]) -> None:
    trainer = trainer_cls(257 + 6, SPECIAL)
    vocab, merges = trainer.train_from_iterator(WORDS)
    expected = [b'st', b'est', b'ow', b'low', b'west', b'ne']

    assert len(merges) == 6
    assert vocab[0] == b'<|endoftext|>'
    assert [vocab[i] for i in range(1, 257)] == [bytes([b]) for b in range(256)]
    assert [vocab[i] for i in range(257, 263)] == expected


def test_special_tokens_excluded_from_merges(
    trainer_cls: Callable[..., BPETrainerBase],
) -> None:
    words = trainer_cls(300, SPECIAL).pretokenize(['ab<|endoftext|>ab'])
    assert words == {(b'a', b'b'): 2}


def test_vocab_size_too_small(trainer_cls: Callable[..., BPETrainerBase]) -> None:
    with pytest.raises(ValueError):
        trainer_cls(256, SPECIAL)


@pytest.mark.parametrize('method', ['pretokenize', 'train_from_iterator'])
def test_trainer_rejects_single_string(
    trainer_cls: Callable[..., BPETrainerBase], method: str
) -> None:
    trainer = trainer_cls(300)
    with pytest.raises(TypeError, match='Expected an iterator of texts'):
        getattr(trainer, method)('ab')


def test_tokenizer_encode_example(tokenizer: BPETokenizerBase) -> None:
    assert [tokenizer.vocab[i] for i in tokenizer.encode('newest')] == [b'ne', b'west']


def test_tokenizer_encode_batch(tokenizer: BPETokenizerBase) -> None:
    assert tokenizer.encode_batch(iter(CORPUS)) == [
        tokenizer.encode(text) for text in CORPUS
    ]


@pytest.mark.parametrize('count', [None, 1, 2], ids=['automatic', 'single', 'multiple'])
def test_fast_bpe_worker_count(count: int | None) -> None:
    expected = parallel.get_num_workers(count)

    trainer = FastBPETrainer(257, num_workers=count)
    tokenizer = FastBPETokenizer({0: b'a'}, [], num_workers=count)

    assert trainer.num_workers == expected
    assert tokenizer.num_workers == expected


@pytest.mark.parametrize('count', [0, -1])
def test_fast_bpe_rejects_invalid_worker_count(count: int) -> None:
    with pytest.raises(ValueError, match='at least 1'):
        FastBPETrainer(257, num_workers=count)

    with pytest.raises(ValueError, match='at least 1'):
        FastBPETokenizer({0: b'a'}, [], num_workers=count)

    with pytest.raises(ValueError, match='at least 1'):
        FastBPETokenizer.train_from_iterator(['ab'], 257, num_workers=count)


@pytest.mark.parametrize('legacy', [False, True], ids=['native', 'legacy'])
def test_fast_tokenizer_train_with_multiple_workers(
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

    assert tokenizer.num_workers == 2
    assert tokenizer.vocab == expected.vocab
    assert tokenizer.merges == expected.merges


@pytest.mark.parametrize(
    'num_workers, gil_enabled, warning_count',
    [
        pytest.param(1, True, 0, id='single-worker'),
        pytest.param(2, False, 0, id='threads-without-gil'),
        pytest.param(2, True, 1, id='threads-with-gil'),
    ],
)
def test_fast_tokenizer_encode_batch_worker_configuration(
    monkeypatch: MonkeyPatch, num_workers: int, gil_enabled: bool, warning_count: int
) -> None:
    monkeypatch.setattr(fast_bpe, 'has_gil', lambda: gil_enabled)
    vocab = {0: b'a', 1: b'b', 2: b'ab'}
    tokenizer = FastBPETokenizer(vocab, [(b'a', b'b')], num_workers=num_workers)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        encoded = tokenizer.encode_batch(iter(['ba', 'ab', '']))

    assert encoded == [[1, 0], [2], []]
    assert len(caught) == warning_count
    if warning_count:
        assert caught[0].category is UserWarning
        assert 'Global Interpreter Lock' in str(caught[0].message)


def test_fast_tokenizer_encode_batch_rejects_single_string() -> None:
    tokenizer = FastBPETokenizer({0: b'a'}, [], num_workers=1)
    with pytest.raises(TypeError, match='Expected an iterable of texts'):
        tokenizer.encode_batch('a')


def test_fast_tokenizer_clear_cache() -> None:
    tokenizer = FastBPETokenizer({0: b'a'}, [], num_workers=1)
    assert tokenizer.encode('a') == [0]
    assert tokenizer._encode_cached.cache_info().currsize == 1

    tokenizer.clear_cache()

    assert tokenizer._encode_cached.cache_info().currsize == 0
    assert tokenizer.encode('a') == [0]


def test_tokenizer_roundtrip(tokenizer: BPETokenizerBase) -> None:
    text = 'low  lower\n\tnewest<|endoftext|>héllo 你好 <|endoftext|>'
    ids = tokenizer.encode(text)
    assert tokenizer.decode(iter(ids)) == text
    assert ids.count(tokenizer.token_to_id[b'<|endoftext|>']) == 2


def test_tokenizer_overlapping_special_tokens(
    tokenizer_cls: type[BPETokenizerBase],
) -> None:
    vocab = {i: bytes([i]) for i in range(256)}
    tok = tokenizer_cls(vocab, [], ['<a>', '<a><a>'])
    ids = tok.encode('x<a><a>y<a>')
    assert [tok.vocab[i] for i in ids] == [b'x', b'<a><a>', b'y', b'<a>']


@pytest.mark.parametrize('loader_cls', [BPETokenizer, FastBPETokenizer])
def test_tokenizer_save_load(
    tokenizer: BPETokenizerBase, loader_cls: type[BPETokenizerBase], tmp_path: Path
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
    tokenizer_cls: type[BPETokenizerBase], tmp_path: Path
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
