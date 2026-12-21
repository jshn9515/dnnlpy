import logging
import sys
from collections.abc import Iterator
from pathlib import Path
from unittest.mock import patch

import datasets as ds
import numpy as np
import pytest

import dnnlpy
import dnnlpy.tokenizers as dltk
from dnnlpy.cli.cs336.assignment1 import encode_bpe, train_bpe

LINES = [
    'once upon a time there was a little cat.\n',
    '\n',
    'the café cat sat on the mat. 🐈\n',
    '<|endoftext|>\n',
] * 50


@pytest.fixture
def fake_dataset(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Replace the Hub download with a small in-memory dataset.

    Returns the list of ``(name, split)`` pairs that were requested.
    """
    calls: list[tuple[str, str]] = []

    def load_dataset(name: str, split: str) -> ds.Dataset:
        calls.append((name, split))
        return ds.Dataset.from_dict({'text': LINES})

    monkeypatch.setattr(train_bpe, 'load_dataset', load_dataset)
    monkeypatch.setattr(encode_bpe, 'load_dataset', load_dataset)
    return calls


def run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, 'argv', ['dnnlpy-cs336-a1-encode-bpe', *argv])
    encode_bpe.main()


def save_tokenizer(path: Path) -> dltk.BPETokenizer:
    tokenizer = dltk.BPETokenizer.train_from_iterator(LINES, 270, ['<|endoftext|>'])
    tokenizer.save(path)
    return tokenizer


@pytest.mark.parametrize('fast', [False, True])
@pytest.mark.filterwarnings('ignore:.*Global Interpreter Lock:UserWarning')
@pytest.mark.parametrize('split', ['train', 'validation'])
def test_encode_with_trained_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_dataset: list[tuple[str, str]],
    split: str,
    fast: bool,
):
    """The tokenizer saved by ``train_bpe`` is found and used for both splits."""
    options = ['-d', 'tinystories', '-v', '270', '-o', str(tmp_path)]
    monkeypatch.setattr(sys, 'argv', ['dnnlpy-cs336-a1-train-bpe', *options])
    train_bpe.main()
    if fast:
        options += ['--fast', '-j', '2']
    run(monkeypatch, *options, '-s', split, '-b', '7')

    assert fake_dataset == [('tinystories', 'train'), ('tinystories', split)]
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        'tinystories-train-bpe-270.json',
        f'tinystories-{split}-bpe-270.npy',
    ]

    tokenizer = dltk.BPETokenizer.load(tmp_path / 'tinystories-train-bpe-270.json')
    token_ids = np.load(tmp_path / f'tinystories-{split}-bpe-270.npy', mmap_mode='r')
    assert token_ids.dtype == np.uint16
    assert token_ids.tolist() == [i for line in LINES for i in tokenizer.encode(line)]
    assert tokenizer.decode(token_ids.tolist()) == ''.join(LINES)


@pytest.mark.parametrize(
    ('dataset', 'vocab_size'),
    [('tinystories', 10000), ('openwebtext', 32000)],
)
def test_missing_tokenizer(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_dataset: list[tuple[str, str]],
    caplog: pytest.LogCaptureFixture,
    dataset: str,
    vocab_size: int,
):
    """A missing tokenizer is logged as an error before any dataset is loaded."""
    output = tmp_path / 'missing'
    with pytest.raises(SystemExit) as excinfo:
        run(monkeypatch, '-d', dataset, '-s', 'validation', '-o', str(output))

    assert excinfo.value.code == 1
    (record,) = caplog.records
    assert record.levelno == logging.ERROR
    assert str(output / f'{dataset}-train-bpe-{vocab_size}.json') in record.message
    assert fake_dataset == []
    assert not output.exists()


@pytest.mark.parametrize(
    ('max_id', 'dtype'),
    [
        (2**8 - 1, np.uint8),
        (2**8, np.uint16),
        (2**16 - 1, np.uint16),
        (2**16, np.uint32),
        (2**32 - 1, np.uint32),
        (2**32, np.uint64),
    ],
)
def test_dtype_fits_largest_token_id(tmp_path: Path, max_id: int, dtype: type):
    tokenizer = dltk.BPETokenizer({0: b'a', max_id: b'b'}, [])
    path = tmp_path / 'ids.npy'

    assert encode_bpe.encode_to_file(tokenizer, [['ab'], ['b']], path) == (3, 3)
    token_ids = np.load(path)
    assert token_ids.dtype == dtype
    assert token_ids.tolist() == [0, max_id, max_id]


def test_empty_dataset(tmp_path: Path):
    path = tmp_path / 'ids.npy'
    tokenizer = dltk.BPETokenizer({0: b'a'}, [])

    assert encode_bpe.encode_to_file(tokenizer, [], path) == (0, 0)
    assert np.load(path).shape == (0,)


def test_interrupted_run_keeps_previous_file(tmp_path: Path):
    def batches() -> Iterator[list[str]]:
        yield ['a']
        raise KeyboardInterrupt

    path = tmp_path / 'ids.npy'
    tokenizer = dltk.BPETokenizer({0: b'a'}, [])
    encode_bpe.encode_to_file(tokenizer, [['aa']], path)

    with pytest.raises(KeyboardInterrupt):
        encode_bpe.encode_to_file(tokenizer, batches(), path)

    assert list(tmp_path.iterdir()) == [path]
    assert np.load(path).tolist() == [0, 0]


def test_concurrent_runs_use_separate_temporary_files(tmp_path: Path):
    path = tmp_path / 'ids.npy'
    tokenizer = dltk.BPETokenizer({0: b'a'}, [])

    def batches() -> Iterator[list[str]]:
        yield ['aa']
        # Another run saves to the same path while this run is still writing.
        assert encode_bpe.encode_to_file(tokenizer, [['a']], path) == (1, 1)
        assert np.load(path).tolist() == [0]
        yield ['a']

    assert encode_bpe.encode_to_file(tokenizer, batches(), path) == (3, 3)
    assert list(tmp_path.iterdir()) == [path]
    assert np.load(path).tolist() == [0, 0, 0]


@pytest.mark.parametrize(
    ('options', 'gil', 'name', 'num_workers', 'warn'),
    [
        ([], True, 'BPETokenizer', 1, False),
        (['-f'], True, 'FastBPETokenizer', 1, False),
        (['-j', '1'], True, 'FastBPETokenizer', 1, False),
        (['-j', '2'], True, 'FastBPETokenizer', 1, True),
        (['-j', '2'], False, 'FastBPETokenizer', 2, False),
        (['--fast', '-j', '2'], False, 'FastBPETokenizer', 2, False),
        (['-f'], False, 'FastBPETokenizer', 6, False),
    ],
)
@pytest.mark.usefixtures('fake_dataset')
@pytest.mark.filterwarnings('ignore:.*Global Interpreter Lock:UserWarning')
def test_logs_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    options: list[str],
    gil: bool,
    name: str,
    num_workers: int,
    warn: bool,
):
    monkeypatch.setattr(encode_bpe, 'has_gil', lambda: gil)
    monkeypatch.setattr(encode_bpe, 'get_num_workers', lambda n: 6 if n is None else n)
    caplog.set_level(logging.INFO, logger=encode_bpe.__name__)
    save_tokenizer(tmp_path / 'tinystories-train-bpe-270.json')
    run(monkeypatch, '-d', 'tinystories', '-v', '270', '-o', str(tmp_path), *options)

    num_bytes = len(''.join(LINES).encode('utf-8'))
    messages = '\n'.join(caplog.messages)
    assert ('Falling back to single-threaded encoding' in messages) == warn
    assert f"Loaded '{name}' from tinystories-train-bpe-270.json." in messages
    assert 'Loaded 200 lines.' in messages
    assert f'uint16 token IDs with num_workers={num_workers}.' in messages
    assert 'Memory (RSS):' in messages
    assert f'Encoded {num_bytes:,} bytes into' in messages
    assert 'Saved token IDs to tinystories-train-bpe-270.npy.' in messages


@pytest.mark.parametrize('flag', ['-c', '--chunk_size', '--chunk-size'])
@pytest.mark.usefixtures('fake_dataset')
@pytest.mark.filterwarnings('ignore:.*Global Interpreter Lock:UserWarning')
def test_chunk_size(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, flag: str):
    monkeypatch.setattr(encode_bpe, 'has_gil', lambda: False)
    save_tokenizer(tmp_path / 'tinystories-train-bpe-270.json')
    options = ['-d', 'tinystories', '-v', '270', '-o', str(tmp_path), '-j', '2']

    with patch.object(
        dltk.FastBPETokenizer,
        '_encode_chunk',
        autospec=True,
        side_effect=dltk.FastBPETokenizer._encode_chunk,
    ) as encode_chunk:
        run(monkeypatch, *options, flag, '64')

    chunk_size = sorted(len(call.args[1]) for call in encode_chunk.call_args_list)
    assert chunk_size == [8, 64, 64, 64]


@pytest.mark.parametrize(
    'argv',
    [
        [],  # --dataset is required
        ['-d', 'wikipedia'],
        ['-d', 'tinystories', '-s', 'test'],
        ['-d', 'tinystories', '-b', '0'],
        ['-d', 'tinystories', '-c', '0'],
        ['-d', 'tinystories', '--chunk_size', '-1'],
        ['-d', 'tinystories', '-r', '0'],
        ['-d', 'tinystories', '-j', '0'],
        ['-d', 'tinystories', '-f', '-j', '-1'],
        ['-d', 'tinystories', '--path', 'out'],
    ],
)
def test_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch,
    fake_dataset: list[tuple[str, str]],
    argv: list[str],
):
    with pytest.raises(SystemExit) as excinfo:
        run(monkeypatch, *argv)

    assert excinfo.value.code == 2
    assert fake_dataset == []


def test_version(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as excinfo:
        run(monkeypatch, '--version')

    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip().endswith(dnnlpy.__version__)
