from typing import Any

import datasets as ds
import pytest

from dnnlpy.cli.cs336.assignment1 import _bpe_utils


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
def test_load_dataset(
    monkeypatch: pytest.MonkeyPatch, name: str, split: str, repo: str, file: str
):
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = []
    dataset = ds.Dataset.from_dict({'text': ['a\n']})

    def fake_load_dataset(*args: Any, **kwargs: Any) -> ds.Dataset:
        calls.append((args, kwargs))
        return dataset

    monkeypatch.setattr(ds, 'load_dataset', fake_load_dataset)

    assert _bpe_utils.load_dataset(name, split) is dataset
    assert calls == [
        (
            (repo,),
            {
                'data_files': {split: file},
                'split': split,
                'keep_linebreaks': True,
            },
        )
    ]


def test_batch_dataset():
    dataset = ds.Dataset.from_dict({'text': [str(i) for i in range(5)]})
    batches = list(_bpe_utils.batch_dataset(dataset, batch_size=2))

    assert batches == [['0', '1'], ['2', '3'], ['4']]
