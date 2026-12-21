"""
Train a byte-level BPE tokenizer on TinyStories or OpenWebText and save it to JSON.

.. code-block:: bash

    dnnlpy-cs336-a1-train-bpe.exe --dataset tinystories --vocab-size 10000 -f

Training defaults to the ``train`` split. Use this split if you plan to run
``encode_bpe.py``, which loads the same tokenizer for both training and validation data.

By default, training uses ``BPETokenizer`` with one worker. Pass ``-f`` (``--fast``) to
use ``FastBPETokenizer``, which updates pair counts incrementally after each merge. With
the GIL disabled, ``-f`` uses one worker per available logical CPU for pre-tokenization.
Pass ``-j N`` to set the worker count. Even ``-j 1`` implies ``-f``.

.. warning::

    For ``num_workers > 1``, use free-threaded Python with the GIL disabled.
    With the GIL enabled, the CLI keeps the fast trainer on one worker and
    warns if you explicitly request more.

For all options, run

.. code-block:: bash

    dnnlpy-cs336-a1-train-bpe.exe -h
"""

import argparse
import time
from pathlib import Path

import dnnlpy
import dnnlpy.tokenizers as dltk
from dnnlpy.parallel import get_num_workers, has_gil

from ._bpe_utils import (
    DATASETS,
    DEFAULT_VOCAB_SIZES,
    batch_dataset,
    configure_logging,
    load_dataset,
)

__all__ = ['main']

logger = configure_logging(__name__)


def train(args: argparse.Namespace) -> dltk.BPETokenizer:
    """Train the BPE tokenizer selected by ``args`` and return it."""
    logger.info(f'Loading the {args.split} split of {args.dataset}.')
    dataset = load_dataset(args.dataset, args.split)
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
    """Parse CLI arguments, train the tokenizer, and save it to JSON."""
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
        default=100,
        help='Sampling rate for the memory monitor. The monitor will sample the process '
        'memory usage every `1/N` seconds.',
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
        help='Use FastBPETokenizer for training.',
    )
    parser.add_argument(
        '-j',
        '--num-workers',
        type=int,
        help='Number of worker threads. Implies --fast. Defaults to the number of '
        'available logical CPUs. With the GIL enabled, always uses one worker.',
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
    args.fast = args.fast or args.num_workers is not None

    if args.vocab_size is None:
        args.vocab_size = DEFAULT_VOCAB_SIZES[args.dataset]
    if args.batch_size < 1:
        parser.error('--batch-size must be at least 1.')
    if args.sampling_rate <= 0:
        parser.error('--sampling-rate must be positive.')
    if args.num_workers is not None and args.num_workers < 1:
        parser.error('--num-workers must be at least 1.')

    if args.fast:
        if has_gil():
            if args.num_workers is not None and args.num_workers > 1:
                logger.warning(
                    'The GIL is enabled. Falling back to single-threaded training.'
                )
            args.num_workers = 1
        else:
            args.num_workers = get_num_workers(args.num_workers)

    tokenizer = train(args)
    report(tokenizer)

    args.output = Path(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f'{args.dataset}-{args.split}-bpe-{args.vocab_size}.json'
    tokenizer.save(path)
    logger.info(f'Saved tokenizer to {path.name}.')


if __name__ == '__main__':
    main()
