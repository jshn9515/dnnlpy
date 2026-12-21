"""
Encode TinyStories or OpenWebText with the tokenizer trained on the ``train`` split.

.. code-block:: bash

    dnnlpy-cs336-a1-encode-bpe.exe --dataset tinystories --split validation -j 4

Use the same ``--output`` directory and ``--vocab-size`` as in ``train_bpe.py``. The
tokenizer encodes each line independently, including its line ending. Tokens cannot span
lines, so the IDs may differ from encoding the entire file as one string. The CLI
appends each batch of IDs in input order to a single one-dimensional NumPy array without
adding separators.

By default, encoding uses ``BPETokenizer`` with one worker. Pass ``-f`` (``--fast``) to
use ``FastBPETokenizer``, which caches token IDs for repeated words. With the GIL
disabled, ``-f`` uses one worker per available logical CPU. Pass ``-j N`` to set the
worker count. Even ``-j 1`` implies ``-f``.

.. warning::

    For ``num_workers > 1``, use free-threaded Python with the GIL disabled.
    With the GIL enabled, the CLI keeps the fast trainer on one worker and
    warns if you explicitly request more.

``--batch-size`` sets the number of lines per batch. With multiple workers,
``--chunk-size`` limits the number of lines per task within each batch.

For all options, run

.. code-block:: bash

    dnnlpy-cs336-a1-encode-bpe.exe -h
"""

import argparse
import os
import sys
import tempfile
import time
from collections.abc import Iterable
from itertools import chain
from pathlib import Path
from typing import IO

import numpy as np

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


def get_dtype(vocab: dict[int, bytes]) -> np.dtype[np.unsignedinteger]:
    """Return the smallest unsigned integer dtype that fits every token ID."""
    max_token_id = max(vocab)

    if max_token_id < 2**8:
        dtype = np.uint8
    elif max_token_id < 2**16:
        dtype = np.uint16
    elif max_token_id < 2**32:
        dtype = np.uint32
    else:
        dtype = np.uint64

    return np.dtype(dtype)


def write_array_header(fp: IO[bytes], dtype: np.dtype, length: int) -> None:
    """Write the ``.npy`` header of a 1-D array at the start of the file."""
    fp.seek(0)
    np.lib.format.write_array_header_2_0(
        fp,
        {
            'descr': np.lib.format.dtype_to_descr(dtype),
            'fortran_order': False,
            'shape': (length,),
        },
    )


def encode_to_file(
    tokenizer: dltk.BPETokenizer,
    batches: Iterable[list[str]],
    path: Path,
    num_workers: int = 1,
    chunk_size: int = 256,
) -> tuple[int, int]:
    """Stream batches to a NumPy file and return byte and token counts."""
    dtype = get_dtype(tokenizer.vocab)
    num_bytes = 0
    num_tokens = 0

    # Each run writes to its own temporary file next to the output, so concurrent runs
    # never share a partial file and the final replace stays on one file system. The
    # file is kept when closed and removed on exit if it was not moved to `path`.
    with tempfile.NamedTemporaryFile(
        'wb',
        dir=path.parent,
        prefix=f'{path.name}.',
        suffix='.partial',
        delete_on_close=False,
    ) as fp:
        # The length is unknown until the end. NumPy pads the header so that it can
        # be rewritten in place with a larger length.
        write_array_header(fp.file, dtype, 0)
        start = fp.tell()

        for batch in batches:
            if isinstance(tokenizer, dltk.FastBPETokenizer):
                encodings = tokenizer.encode_batch(
                    batch, num_workers=num_workers, chunk_size=chunk_size
                )
            else:
                encodings = tokenizer.encode_batch(batch)

            token_ids = np.fromiter(chain.from_iterable(encodings), dtype=dtype)
            token_ids.tofile(fp)

            # Fast path for ASCII text
            num_bytes += sum(
                len(text) if text.isascii() else len(text.encode('utf-8'))
                for text in batch
            )
            num_tokens += len(token_ids)

        write_array_header(fp, dtype, num_tokens)
        if fp.tell() != start:
            raise RuntimeError('The size of the NumPy header changed.')

        fp.close()
        os.replace(fp.name, path)

    return num_bytes, num_tokens


def encode(args: argparse.Namespace, tokenizer: dltk.BPETokenizer, path: Path) -> None:
    """Encode the dataset selected by ``args`` and save it to ``path``."""
    logger.info(f'Loading the {args.split} split of {args.dataset}.')
    dataset = load_dataset(args.dataset, args.split)
    logger.info(f'Loaded {len(dataset):,} lines.')

    batches = batch_dataset(dataset, args.batch_size)
    dtype = get_dtype(tokenizer.vocab)
    num_workers = args.num_workers if args.fast else 1
    logger.info(f'Encoding to {dtype} token IDs with {num_workers=}.')

    with dnnlpy.MemoryMonitor(1 / args.sampling_rate) as memory:
        t1 = time.perf_counter()
        num_bytes, num_tokens = encode_to_file(
            tokenizer,
            batches,
            path,
            num_workers=num_workers,
            chunk_size=args.chunk_size,
        )
        t2 = time.perf_counter()

    logger.info(
        f'Encoding complete. Time: {t2 - t1:.4f} seconds '
        f'({num_bytes / (t2 - t1) / 1e6:.2f} MB/s).'
    )
    logger.info(
        f'Memory (RSS): {memory.baseline} before encoding, '
        f'{memory.peak} peak during encoding (+{memory.increase}).'
    )
    logger.info(
        f'Encoded {num_bytes:,} bytes into {num_tokens:,} tokens '
        f'({num_bytes / max(num_tokens, 1):.2f} bytes/token).'
    )


def main():
    """Parse CLI arguments, load the tokenizer, and encode the dataset."""
    parser = argparse.ArgumentParser(
        prog='dnnlpy-cs336-a1-encode-bpe.exe',
        description='CS336 Assignment 1: Encode the specified dataset with the BPE '
        'tokenizer trained on its train split by `dnnlpy-cs336-a1-train-bpe.exe`.',
        epilog='Example: `dnnlpy-cs336-a1-encode-bpe.exe --dataset tinystories`',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        add_help=False,
    )
    parser.add_argument(
        '-d',
        '--dataset',
        type=str,
        choices=list(DATASETS),
        required=True,
        help='The name of the dataset to encode.',
    )
    parser.add_argument(
        '-s',
        '--split',
        type=str,
        choices=['train', 'validation'],
        default='train',
        help='The split of the dataset to encode. Both splits are encoded with the '
        'tokenizer trained on the train split.',
    )
    parser.add_argument(
        '-v',
        '--vocab-size',
        type=int,
        default=None,
        help='The --vocab-size that the tokenizer was trained with. '
        'Defaults to 10000 for TinyStories and 32000 for OpenWebText.',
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
        default=65536,
        help='Number of lines encoded in each batch. The lines of a batch are divided '
        'among the worker threads.',
    )
    parser.add_argument(
        '-c',
        '--chunk-size',
        '--chunk_size',
        type=int,
        default=256,
        help='Maximum number of lines per worker task within a batch. '
        'Only applies when encoding with multiple workers.',
    )
    parser.add_argument(
        '-f',
        '--fast',
        action='store_true',
        help='Use FastBPETokenizer to cache token IDs for repeated words.',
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
        help='Specify the directory that holds the trained tokenizer. The token IDs '
        'are saved to the same directory.',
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
    if args.chunk_size < 1:
        parser.error('--chunk-size must be at least 1.')
    if args.sampling_rate <= 0:
        parser.error('--sampling-rate must be positive.')
    if args.num_workers is not None and args.num_workers < 1:
        parser.error('--num-workers must be at least 1.')

    if args.fast:
        if has_gil():
            if args.num_workers is not None and args.num_workers > 1:
                logger.warning(
                    'The GIL is enabled. Falling back to single-threaded encoding.'
                )
            args.num_workers = 1
        else:
            args.num_workers = get_num_workers(args.num_workers)

    # `train_bpe.py` saves the tokenizer under this name.
    path = args.output / f'{args.dataset}-train-bpe-{args.vocab_size}.json'
    if not path.is_file():
        logger.error(
            f'Tokenizer not found at {path}. '
            'Train it first with `dnnlpy-cs336-a1-train-bpe.exe`.'
        )
        sys.exit(1)

    if args.fast:
        tokenizer = dltk.FastBPETokenizer.load(path)
    else:
        tokenizer = dltk.BPETokenizer.load(path)
    logger.info(f'Loaded {type(tokenizer).__name__!r} from {path.name}.')

    path = args.output / f'{args.dataset}-{args.split}-bpe-{args.vocab_size}.npy'
    encode(args, tokenizer, path)
    logger.info(f'Saved token IDs to {path.name}.')


if __name__ == '__main__':
    main()
