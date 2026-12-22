import os
from itertools import batched

import dnnlpy.tokenizers as dltk

__all__ = [
    'get_tokenizer',
    'run_train_bpe',
]


def get_tokenizer(
    vocab: dict[int, bytes],
    merges: list[tuple[bytes, bytes]],
    special_tokens: list[str] | None = None,
) -> dltk.BPETokenizer:
    """Given a vocabulary, a list of merges, and a list of special tokens, return
    a BPE tokenizer that uses the provided vocab, merges, and special tokens.

    Args:
        vocab (dict[int, bytes]): The tokenizer vocabulary, a mapping from int (token ID
            in the vocabulary) to bytes (token bytes).
        merges (list[tuple[bytes, bytes]]): BPE merges. Each list item is a tuple of
            bytes (<token1>, <token2>), representing that <token1> was merged with
            <token2>. Merges are ordered by order of creation.
        special_tokens (list[str] | None, optional): A list of string special tokens for
            the tokenizer. These strings will never be split into multiple tokens, and
            will always be kept as a single token. If special tokens overlap, the
            longest one is matched first. Special tokens missing from ``vocab`` are
            added with new IDs. Defaults to ``None`` for no special tokens.

    Returns:
        dltk.BPETokenizer: A BPE tokenizer that uses the provided vocab, merges, and
        special tokens.
    """
    return dltk.BPETokenizer(vocab, merges, special_tokens=special_tokens or ())


def run_train_bpe(
    input_path: str | os.PathLike[str],
    vocab_size: int,
    special_tokens: list[str],
    num_workers: int | None = None,
) -> dltk.FastBPETokenizer:
    """Given the path to an input corpus, train a BPE tokenizer and return it.

    Args:
        input_path (str | os.PathLike[str]): Path to the UTF-8 encoded BPE tokenizer
            training data. The whole file is read into memory and pre-tokenized as one
            text, so runs of whitespace that span several lines stay intact.
        vocab_size (int): Maximum number of items in the tokenizer's vocabulary,
            including special tokens and the 256 single-byte tokens.
        special_tokens (list[str]): A list of string special tokens to be added to the
            tokenizer vocabulary. These strings will never be split into multiple
            tokens, and will always be kept as a single token. If these special tokens
            occur in the training data, the text is split at them, and they are not
            counted when learning merges.
        num_workers (int | None, optional): Number of worker threads to use for
            training. Defaults to ``None`` to select the worker count from the available
            logical CPUs. The file is a single text, so extra workers do not speed up
            training.

    Returns:
        dltk.FastBPETokenizer: The trained BPE tokenizer. Its ``vocab`` attribute maps
        int (token ID) to bytes (token bytes). Its ``merges`` attribute is a list of
        tuples of bytes (<token1>, <token2>), representing that <token1> was merged with
        <token2>, ordered by order of creation.

    Raises:
        ValueError: If ``vocab_size`` cannot fit all special tokens and the 256
            single-byte tokens.
        ValueError: If ``num_workers`` is less than one.

    Warns:
        UserWarning: If training uses multiple threads and the GIL is enabled.
    """
    with open(input_path, encoding='utf-8') as fp:
        return dltk.FastBPETokenizer.train_from_iterator(
            (''.join(lines) for lines in batched(fp, 1024)),
            vocab_size,
            special_tokens=special_tokens,
            num_workers=num_workers,
        )
