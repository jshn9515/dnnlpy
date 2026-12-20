import logging
import os
from collections.abc import Iterator
from typing import cast

import datasets as ds
import huggingface_hub as hf
from rich.logging import RichHandler

# Hugging Face repository and raw text files for each dataset and split.
DATASETS = {
    'tinystories': (
        'roneneldan/TinyStories',
        {
            'train': 'TinyStoriesV2-GPT4-train.txt',
            'validation': 'TinyStoriesV2-GPT4-valid.txt',
        },
    ),
    'openwebtext': (
        'stanford-cs336/owt-sample',
        {
            'train': 'owt_train.txt.gz',
            'validation': 'owt_valid.txt.gz',
        },
    ),
}

# Vocabulary sizes suggested by the CS336 assignment handout.
DEFAULT_VOCAB_SIZES = {
    'tinystories': 10000,
    'openwebtext': 32000,
}


def configure_logging(name: str) -> logging.Logger:
    """Configure logging for the `dnnlpy` CLI tools.

    Only this module logs at ``DNNL_LOG_LEVEL``. Other libraries (e.g. ``httpx``
    requests made by ``huggingface_hub``) stay at the root level, which shows warnings
    and errors only.
    """
    logger = logging.getLogger(name)
    logger.setLevel(os.getenv('DNNL_LOG_LEVEL', 'INFO').upper())

    # Silence Hugging Face info messages and progress bars.
    ds.logging.set_verbosity_error()
    ds.disable_progress_bars()
    hf.logging.set_verbosity_error()

    logging.basicConfig(
        level=logging.WARNING,
        format='%(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=[
            RichHandler(
                show_time=True,
                show_level=True,
                show_path=False,
                rich_tracebacks=True,
            ),
        ],
    )
    logging.captureWarnings(True)
    return logger


def load_dataset(name: str, split: str) -> ds.Dataset:
    """Load one split of a raw dataset from the Hugging Face Hub.

    Each row holds one line of the file. Line breaks are kept so that newline characters
    are counted during pre-tokenization.
    """
    repo, files = DATASETS[name]
    dataset = ds.load_dataset(
        repo,
        data_files={split: files[split]},
        split=split,
        keep_linebreaks=True,
    )
    return dataset


def batch_dataset(dataset: ds.Dataset, batch_size: int) -> Iterator[list[str]]:
    """Yield the ``text`` column of the dataset in batches of ``batch_size`` lines."""
    for batch in dataset.iter(batch_size=batch_size):
        batch = cast(dict[str, list[str]], batch)
        yield batch['text']
