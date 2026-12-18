import logging
import sys
from pathlib import Path
from typing import Any

import datasets as ds
import pytest

import dnnlpy
import dnnlpy.tokenizers as dltk
from dnnlpy.cli.cs336.assignment1 import train_bpe

LINES = [
    'once upon a time there was a little cat.\n',
    'the cat sat on the mat.\n',
    '<|endoftext|>\n',
] * 50


@pytest.fixture
def fake_dataset(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    """Replace the Hub download with a small in-memory dataset.

    Returns the list of ``(name, split)`` pairs that were requested.
    """
    calls: list[tuple[str, str]] = []

    def load_text_dataset(name: str, split: str) -> ds.Dataset:
        calls.append((name, split))
        return ds.Dataset.from_dict({'text': LINES})

    monkeypatch.setattr(train_bpe, 'load_text_dataset', load_text_dataset)
    return calls


def run(monkeypatch: pytest.MonkeyPatch, *argv: str) -> None:
    monkeypatch.setattr(sys, 'argv', ['dnnlpy-cs336-a1-train-bpe', *argv])
    train_bpe.main()


@pytest.mark.parametrize(
    ('name', 'split', 'repo', 'file'),
    [
        (
            'tinystories',
            'train',
            'roneneldan/TinyStories',
            'TinyStoriesV2-GPT4-train.txt',
        ),
        (
            'tinystories',
            'validation',
            'roneneldan/TinyStories',
            'TinyStoriesV2-GPT4-valid.txt',
        ),
        ('openwebtext', 'train', 'stanford-cs336/owt-sample', 'owt_train.txt.gz'),
        ('openwebtext', 'validation', 'stanford-cs336/owt-sample', 'owt_valid.txt.gz'),
    ],
)
def test_load_text_dataset(
    monkeypatch: pytest.MonkeyPatch, name: str, split: str, repo: str, file: str
):
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    dataset = ds.Dataset.from_dict({'text': ['a\n']})

    def fake_load_dataset(*args: Any, **kwargs: Any) -> ds.Dataset:
        calls.append((args, kwargs))
        return dataset

    monkeypatch.setattr(ds, 'load_dataset', fake_load_dataset)

    assert train_bpe.load_text_dataset(name, split) is dataset
    assert calls == [
        (
            (repo,),
            {'data_files': {split: file}, 'split': split, 'keep_linebreaks': True},
        )
    ]


def test_batch_dataset():
    dataset = ds.Dataset.from_dict({'text': [str(i) for i in range(5)]})
    batches = list(train_bpe.batch_dataset(dataset, batch_size=2))

    assert batches == [['0', '1'], ['2', '3'], ['4']]


@pytest.mark.parametrize('fast', [False, True])
@pytest.mark.filterwarnings('ignore:.*Global Interpreter Lock:UserWarning')
def test_train_and_save(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_dataset: list[tuple[str, str]],
    fast: bool,
):
    output = tmp_path / 'nested' / 'out'
    options = ['--fast', '-j', '2'] if fast else []
    run(
        monkeypatch,
        '-d',
        'tinystories',
        '-v',
        '270',
        '-b',
        '7',
        '-o',
        str(output),
        *options,
    )

    assert fake_dataset == [('tinystories', 'train')]
    path = output / 'tinystories-train-bpe-270.json'
    assert path.is_file()

    cls = dltk.FastBPETokenizer if fast else dltk.BPETokenizer
    tokenizer = cls.load(path)
    assert len(tokenizer.vocab) == 270
    assert len(tokenizer.merges) == 270 - 256 - 1
    assert b'<|endoftext|>' in tokenizer.vocab.values()
    assert tokenizer.special_tokens == ['<|endoftext|>']
    text = 'the little cat sat.<|endoftext|>'
    assert tokenizer.decode(tokenizer.encode(text)) == text


@pytest.mark.usefixtures('fake_dataset')
@pytest.mark.filterwarnings('ignore:.*Global Interpreter Lock:UserWarning')
def test_fast_matches_regular(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    run(monkeypatch, '-d', 'tinystories', '-v', '275', '-o', str(tmp_path / 'slow'))
    run(
        monkeypatch,
        '-d',
        'tinystories',
        '-v',
        '275',
        '--fast',
        '-o',
        str(tmp_path / 'fast'),
    )

    name = 'tinystories-train-bpe-275.json'
    slow = dltk.BPETokenizer.load(tmp_path / 'slow' / name)
    fast = dltk.FastBPETokenizer.load(tmp_path / 'fast' / name)
    assert slow.vocab == fast.vocab
    assert slow.merges == fast.merges


@pytest.mark.parametrize(
    ('dataset', 'vocab_size'), [('tinystories', 10000), ('openwebtext', 32000)]
)
def test_default_vocab_size(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_dataset: list[tuple[str, str]],
    dataset: str,
    vocab_size: int,
):
    calls: list[dict[str, Any]] = []

    def fake_train(batches: Any, **kwargs: Any) -> dltk.BPETokenizer:
        calls.append(kwargs)
        return dltk.BPETokenizer({i: bytes([i]) for i in range(256)}, [])

    monkeypatch.setattr(dltk.BPETokenizer, 'train_from_iterator', fake_train)
    run(monkeypatch, '-d', dataset, '-s', 'validation', '-o', str(tmp_path))

    assert fake_dataset == [(dataset, 'validation')]
    assert calls == [
        {
            'vocab_size': vocab_size,
            'special_tokens': ['<|endoftext|>'],
            'ignore_case': False,
        }
    ]
    assert (tmp_path / f'{dataset}-validation-bpe-{vocab_size}.json').is_file()


@pytest.mark.usefixtures('fake_dataset')
def test_options_are_forwarded(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
):
    calls: list[dict[str, Any]] = []

    def fake_train(batches: Any, **kwargs: Any) -> dltk.FastBPETokenizer:
        calls.append(kwargs)
        return dltk.FastBPETokenizer({i: bytes([i]) for i in range(256)}, [])

    monkeypatch.setattr(dltk.FastBPETokenizer, 'train_from_iterator', fake_train)
    run(
        monkeypatch,
        '--dataset',
        'openwebtext',
        '--vocab-size',
        '500',
        '--special-tokens',
        '<a>',
        '<b>',
        '--ignore-case',
        '--fast',
        '--num-workers',
        '3',
        '--output',
        str(tmp_path),
    )

    assert calls == [
        {
            'vocab_size': 500,
            'special_tokens': ['<a>', '<b>'],
            'ignore_case': True,
            'num_workers': 3,
        }
    ]


@pytest.mark.usefixtures('fake_dataset')
def test_logs_summary(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
):
    caplog.set_level(logging.INFO, logger=train_bpe.__name__)
    run(monkeypatch, '-d', 'tinystories', '-v', '270', '-o', str(tmp_path))

    messages = '\n'.join(caplog.messages)
    assert 'Loaded 150 lines.' in messages
    assert 'Training BPETokenizer with vocab_size=270' in messages
    assert 'Memory (RSS):' in messages
    assert 'Vocabulary size: 270. Number of merges: 13.' in messages
    assert "Longest token (13 bytes): '<|endoftext|>'." in messages
    assert 'Saved tokenizer to tinystories-train-bpe-270.json.' in messages


@pytest.mark.parametrize(
    'argv',
    [
        [],  # --dataset is required
        ['-d', 'wikipedia'],
        ['-d', 'tinystories', '-s', 'test'],
        ['-d', 'tinystories', '-b', '0'],
        ['-d', 'tinystories', '--path', 'out'],
    ],
)
def test_invalid_arguments(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    fake_dataset: list[tuple[str, str]],
    argv: list[str],
):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as excinfo:
        run(monkeypatch, *argv)

    assert excinfo.value.code == 2
    assert fake_dataset == []


def test_version(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as excinfo:
        run(monkeypatch, '--version')

    assert excinfo.value.code == 0
    assert capsys.readouterr().out.strip().endswith(dnnlpy.__version__)
