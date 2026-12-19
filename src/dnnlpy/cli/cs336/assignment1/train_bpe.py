"""
Trains a byte-level BPE tokenizer on TinyStories or OpenWebText and saves it to JSON.

    > dnnlpy-cs336-a1-train-bpe.exe --dataset tinystories --vocab-size 10000

See the usage string for more details.

    > dnnlpy-cs336-a1-train-bpe.exe --help
"""

import argparse
import logging
import os
import time
from collections.abc import Iterator
from pathlib import Path
from typing import cast

import datasets as ds
import huggingface_hub as hf
from rich.logging import RichHandler

import dnnlpy
import dnnlpy.tokenizers as dltk

__all__ = ['main']

# Only this module logs at `DNNL_LOG_LEVEL`. Other libraries (e.g. `httpx` requests made
# by `huggingface_hub`) stay at the root level, which shows warnings and errors only.
logger = logging.getLogger(__name__)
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


def load_text_dataset(name: str, split: str) -> ds.Dataset:
    """Load one split of a raw text dataset from the Hugging Face Hub.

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


def train(args: argparse.Namespace) -> dltk.BPETokenizer:
    """Train the BPE tokenizer selected by ``args`` and return it."""
    logger.info(f'Loading the {args.split} split of {args.dataset}.')
    dataset = load_text_dataset(args.dataset, args.split)
    logger.info(f'Loaded {len(dataset):,} lines.')

    batches = batch_dataset(dataset, args.batch_size)
    kind = 'FastBPETokenizer' if args.fast else 'BPETokenizer'
    logger.info(
        f'Training {kind} with vocab_size={args.vocab_size}, '
        f'special_tokens={args.special_tokens}.'
    )

    with dnnlpy.MemoryMonitor(1 / args.sampling_rate) as memory:
        t1 = time.perf_counter()
        if args.fast:
            tokenizer = dltk.FastBPETokenizer.train_from_iterator(
                batches,
                vocab_size=args.vocab_size,
                special_tokens=args.special_tokens,
                ignore_case=args.ignore_case,
                num_workers=args.num_workers,
            )
        else:
            tokenizer = dltk.BPETokenizer.train_from_iterator(
                batches,
                vocab_size=args.vocab_size,
                special_tokens=args.special_tokens,
                ignore_case=args.ignore_case,
            )
        t2 = time.perf_counter()

    logger.info(f'Training complete. Time: {t2 - t1:.4f} seconds.')
    logger.info(
        f'Memory (RSS): {memory.baseline} before training, '
        f'{memory.peak} peak during training (+{memory.increase}).'
    )

    return tokenizer


def report(tokenizer: dltk.BPETokenizer) -> None:
    """Log a short summary of the trained tokenizer."""
    longest = max(tokenizer.vocab.values(), key=len)
    logger.info(
        f'Vocabulary size: {len(tokenizer.vocab):,}. '
        f'Number of merges: {len(tokenizer.merges):,}.'
    )
    logger.info(
        f'Longest token ({len(longest)} bytes): '
        f'{longest.decode("utf-8", errors="replace")!r}.'
    )


def main():
    parser = argparse.ArgumentParser(
        prog='dnnlpy-cs336-a1-train-bpe.exe',
        description='CS336 Assignment 1: Train a byte-level BPE tokenizer on the '
        'specified dataset.',
        epilog='Example: `dnnlpy-cs336-a1-train-bpe.exe --dataset tinystories --fast`',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=False,
    )
    parser.add_argument(
        '-d',
        '--dataset',
        type=str,
        choices=list(DATASETS),
        required=True,
        help='The name of the dataset to train on.',
    )
    parser.add_argument(
        '-s',
        '--split',
        type=str,
        choices=['train', 'validation'],
        default='train',
        help='The split of the dataset to train on.',
    )
    parser.add_argument(
        '-v',
        '--vocab-size',
        type=int,
        default=None,
        help='Maximum vocabulary size, including special tokens and the 256 byte tokens. '
        'Defaults to 10000 for TinyStories and 32000 for OpenWebText.',
    )
    parser.add_argument(
        '-t',
        '--special-tokens',
        type=str,
        nargs='*',
        default=['<|endoftext|>'],
        help='Special tokens to add to the vocabulary.',
    )
    parser.add_argument(
        '-i',
        '--ignore-case',
        action='store_true',
        default=False,
        help='Whether to match the GPT-2 pre-tokenization pattern case-insensitively.',
    )
    parser.add_argument(
        '-r',
        '--sampling-rate',
        type=float,
        default=1000,
        help='Sampling rate for the memory monitor. The monitor will sample the process '
        'memory usage every `1/N` milliseconds.',
    )
    parser.add_argument(
        '-b',
        '--batch-size',
        type=int,
        default=1024,
        help='Number of lines passed to the trainer in each batch.',
    )
    parser.add_argument(
        '-f',
        '--fast',
        action='store_true',
        default=False,
        help='Whether to use the multithreaded FastBPETokenizer. '
        'A free-threaded Python is recommended.',
    )
    parser.add_argument(
        '-j',
        '--num-workers',
        type=int,
        default=None,
        help='Number of worker threads for --fast. '
        'Defaults to the number of logical CPUs.',
    )
    parser.add_argument(
        '-o',
        '--output',
        type=Path,
        default=dnnlpy.get_experiment_path() / 'cs336' / 'assignment1',
        help='Specify the directory to save the tokenizer. '
        "This will override the default directory, which is `'~/dnnlpy/experiments'`.",
    )
    parser.add_argument(
        '-V',
        '--version',
        action='version',
        version=f'%(prog)s {dnnlpy.__version__}',
        help='Show the program version number and exit.',
    )
    parser.add_argument(
        '-h',
        '--help',
        action='help',
        help='Show this help message and exit.',
    )
    args = parser.parse_args()

    if args.vocab_size is None:
        args.vocab_size = DEFAULT_VOCAB_SIZES[args.dataset]
    if args.batch_size < 1:
        parser.error('--batch-size must be at least 1.')

    tokenizer = train(args)
    report(tokenizer)

    args.output = Path(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f'{args.dataset}-{args.split}-bpe-{args.vocab_size}.json'
    tokenizer.save(path)
    logger.info(f'Saved tokenizer to {path.name}.')


if __name__ == '__main__':
    main()
