import itertools
import json
import os
import tracemalloc
from collections.abc import Callable, Iterable, Iterator

import tiktoken

import dnnlpy.cs336.assignment1.adapters as adapters
import dnnlpy.tokenizers as dltk
from dnnlpy.tokenizers.bpe.utils import unicode_to_bytes as u2b, word_to_tokens

from .conftest import FIXTURES_PATH

VOCAB_PATH = FIXTURES_PATH / 'gpt2_vocab.json'
MERGES_PATH = FIXTURES_PATH / 'gpt2_merges.txt'

# Encoding the first `MEMORY_TEST_LINES` lines of `tinystories_sample_5M.txt` one by one
# peaks at about 1MB, while encoding them all at once peaks at about 10MB.
MEMORY_TEST_LINES = 5000
MEMORY_LIMIT = int(5e6)


def measure_peak_memory[T](func: Callable[..., T]) -> tuple[T, int]:
    """Run ``func`` and return its result and its peak Python memory in bytes.

    ``tracemalloc`` counts allocations even when Python reuses memory it already holds,
    which OS limits such as ``RLIMIT_AS`` cannot see. ``func`` must do all of its work
    before returning, so it must not return a generator.
    """
    # The cache is shared by all tokenizers. Clear it so the peak doesn't depend on
    # which tests ran before.
    word_to_tokens.cache_clear()

    tracemalloc.start()
    try:
        result = func()
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    return result, peak


def get_tokenizer_from_files(
    vocab_path: str | os.PathLike[str],
    merges_path: str | os.PathLike[str],
    special_tokens: list[str] | None = None,
) -> dltk.BPETokenizer:
    """Get a BPE tokenizer from GPT-2 vocab and merges files.

    The GPT-2 files store token bytes as strings using a byte-to-Unicode mapping. They
    are converted back to the original bytes here.

    Args:
        vocab_path (str | os.PathLike[str]): Path to the vocab file.
        merges_path (str | os.PathLike[str]): Path to the merges file.
        special_tokens (list[str] | None): List of special tokens to add to the
            tokenizer.

    Returns:
        dltk.BPETokenizer: A BPE tokenizer that uses the provided vocab, merges, and
            special tokens.
    """
    with open(vocab_path, encoding='utf-8') as fp:
        gpt2_vocab: dict[str, int] = json.load(fp)

    vocab = {idx: u2b(token) for token, idx in gpt2_vocab.items()}
    merges: list[tuple[bytes, bytes]] = []

    with open(merges_path, encoding='utf-8') as fp:
        for line in fp:
            pair = line.rstrip().split(' ')
            if len(pair) == 2:
                merges.append((u2b(pair[0]), u2b(pair[1])))

    return adapters.get_tokenizer(vocab, merges, special_tokens)


def lazy_encode(tokenizer: dltk.BPETokenizer, texts: Iterable[str]) -> Iterator[int]:
    """Lazily encode texts (e.g., the lines of a file), yielding one ID at a time."""
    for text in texts:
        yield from tokenizer.encode(text)


def test_roundtrip_empty():
    """Test that encoding and decoding an empty string returns an empty string."""
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    test_string = ''
    encoded_ids = tokenizer.encode(test_string)
    decoded_string = tokenizer.decode(encoded_ids)

    assert test_string == decoded_string


def test_empty_matches_tiktoken():
    """Test that encoding and decoding an empty string matches tiktoken."""
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )
    reference = tiktoken.get_encoding('gpt2')

    test_string = ''
    actual_ids = custom.encode(test_string)
    expected_ids = reference.encode(test_string)

    assert actual_ids == expected_ids

    tokenized_string = [custom.decode([x]) for x in actual_ids]
    assert tokenized_string == []

    assert custom.decode(actual_ids) == test_string
    assert reference.decode(expected_ids) == test_string


def test_roundtrip_single_character():
    """Test that encoding and decoding a single character returns the same character."""
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    test_string = 's'
    encoded_ids = tokenizer.encode(test_string)
    decoded_string = tokenizer.decode(encoded_ids)

    assert test_string == decoded_string


def test_single_character_matches_tiktoken():
    """Test that encoding and decoding a single character matches tiktoken."""
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )
    reference = tiktoken.get_encoding('gpt2')

    test_string = 's'

    actual_ids = custom.encode(test_string)
    expected_ids = reference.encode(test_string)

    assert actual_ids == expected_ids

    tokenized_string = [custom.decode([x]) for x in actual_ids]
    assert tokenized_string == ['s']

    assert custom.decode(actual_ids) == test_string
    assert reference.decode(expected_ids) == test_string


def test_roundtrip_single_unicode_character():
    """Test that encoding and decoding a single unicode character returns the same
    character.
    """
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    test_string = '🙃'
    encoded_ids = tokenizer.encode(test_string)
    decoded_string = tokenizer.decode(encoded_ids)

    assert test_string == decoded_string


def test_single_unicode_character_matches_tiktoken():
    """Test that encoding and decoding a single unicode character matches tiktoken."""
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )
    reference = tiktoken.get_encoding('gpt2')

    test_string = '🙃'

    actual_ids = custom.encode(test_string)
    expected_ids = reference.encode(test_string)

    assert actual_ids == expected_ids
    assert custom.decode(actual_ids) == test_string
    assert reference.decode(expected_ids) == test_string


def test_roundtrip_ascii_string():
    """Test that encoding and decoding an ASCII string returns the same string."""
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    test_string = 'Hello, how are you?'
    encoded_ids = tokenizer.encode(test_string)
    decoded_string = tokenizer.decode(encoded_ids)

    assert test_string == decoded_string


def test_ascii_string_matches_tiktoken():
    """Test that encoding and decoding an ASCII string matches tiktoken."""
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>'],
    )
    reference = tiktoken.get_encoding('gpt2')

    test_string = 'Hello, how are you?'

    actual_ids = custom.encode(test_string)
    expected_ids = reference.encode(test_string)

    assert actual_ids == expected_ids

    tokenized_string = [custom.decode([x]) for x in actual_ids]
    assert tokenized_string == ['Hello', ',', ' how', ' are', ' you', '?']

    assert custom.decode(actual_ids) == test_string
    assert reference.decode(expected_ids) == test_string


def test_roundtrip_unicode_string():
    """Test that encoding and decoding a unicode string returns the same string."""
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    test_string = 'Héllò hôw are ü? 🙃'
    encoded_ids = tokenizer.encode(test_string)
    decoded_string = tokenizer.decode(encoded_ids)

    assert test_string == decoded_string


def test_unicode_string_matches_tiktoken():
    """Test that encoding and decoding a unicode string matches tiktoken."""
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>'],
    )
    reference = tiktoken.get_encoding('gpt2')

    test_string = 'Héllò hôw are ü? 🙃'

    actual_ids = custom.encode(test_string)
    expected_ids = reference.encode(test_string)

    assert actual_ids == expected_ids

    assert custom.decode(actual_ids) == test_string
    assert reference.decode(expected_ids) == test_string


def test_roundtrip_unicode_string_with_special_tokens():
    """Test that encoding and decoding a unicode string with special tokens returns the
    same string.
    """
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>'],
    )

    test_string = 'Héllò hôw <|endoftext|><|endoftext|> are ü? 🙃<|endoftext|>'
    encoded_ids = tokenizer.encode(test_string)
    tokenized_string = [tokenizer.decode([x]) for x in encoded_ids]

    # Ensure the special <|endoftext|> token is preserved
    assert tokenized_string.count('<|endoftext|>') == 3

    decoded_string = tokenizer.decode(encoded_ids)
    assert test_string == decoded_string


def test_unicode_string_with_special_tokens_matches_tiktoken():
    """Test that encoding and decoding a unicode string with special tokens matches
    tiktoken.
    """
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>'],
    )
    reference = tiktoken.get_encoding('gpt2')

    test_string = 'Héllò hôw <|endoftext|><|endoftext|> are ü? 🙃<|endoftext|>'

    expected_ids = reference.encode(
        test_string,
        allowed_special={'<|endoftext|>'},
    )
    actual_ids = custom.encode(test_string)

    assert actual_ids == expected_ids
    assert custom.decode(actual_ids) == test_string
    assert reference.decode(expected_ids) == test_string


def test_overlapping_special_tokens():
    """Test that overlapping special tokens are handled correctly."""
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>', '<|endoftext|><|endoftext|>'],
    )

    test_string = 'Hello, how <|endoftext|><|endoftext|> are you?<|endoftext|>'

    encoded_ids = tokenizer.encode(test_string)
    tokenized_string = [tokenizer.decode([x]) for x in encoded_ids]

    # Ensure the double <|endoftext|><|endoftext|> is preserved as a single token
    assert tokenized_string.count('<|endoftext|>') == 1
    assert tokenized_string.count('<|endoftext|><|endoftext|>') == 1
    assert tokenizer.decode(encoded_ids) == test_string


def test_address_roundtrip():
    """Test that encoding and decoding address.txt returns the same string."""
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    with open(FIXTURES_PATH / 'address.txt', encoding='utf-8') as fp:
        corpus_contents = fp.read()

    ids = tokenizer.encode(corpus_contents)
    assert tokenizer.decode(ids) == corpus_contents


def test_address_matches_tiktoken():
    """Test that encoding and decoding the ``address.txt`` fixture matches tiktoken."""
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )
    reference = tiktoken.get_encoding('gpt2')

    corpus_path = FIXTURES_PATH / 'address.txt'
    with open(corpus_path, encoding='utf-8') as fp:
        corpus_contents = fp.read()

    actual_ids = custom.encode(corpus_contents)
    expected_ids = reference.encode(corpus_contents)

    assert actual_ids == expected_ids
    assert custom.decode(actual_ids) == corpus_contents
    assert reference.decode(expected_ids) == corpus_contents


def test_german_roundtrip():
    """Test that encoding and decoding ``german.txt`` returns the same string."""
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    with open(FIXTURES_PATH / 'german.txt', encoding='utf-8') as fp:
        corpus_contents = fp.read()

    ids = tokenizer.encode(corpus_contents)
    assert tokenizer.decode(ids) == corpus_contents


def test_german_matches_tiktoken():
    """Test that encoding and decoding the german.txt fixture matches tiktoken."""
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )
    reference = tiktoken.get_encoding('gpt2')

    corpus_path = FIXTURES_PATH / 'german.txt'
    with open(corpus_path, encoding='utf-8') as fp:
        corpus_contents = fp.read()

    actual_ids = custom.encode(corpus_contents)
    expected_ids = reference.encode(corpus_contents)

    assert actual_ids == expected_ids
    assert custom.decode(actual_ids) == corpus_contents
    assert reference.decode(expected_ids) == corpus_contents


def test_tinystories_sample_roundtrip():
    """Test that encoding and decoding the `tinystories_sample.txt` fixture returns the
    same string.
    """
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    with open(FIXTURES_PATH / 'tinystories_sample.txt', encoding='utf-8') as fp:
        corpus_contents = fp.read()

    ids = tokenizer.encode(corpus_contents)
    assert tokenizer.decode(ids) == corpus_contents


def test_tinystories_matches_tiktoken():
    """Test that encoding and decoding the ``tinystories_sample.txt`` fixture matches
    tiktoken."""
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>'],
    )
    reference = tiktoken.get_encoding('gpt2')

    corpus_path = FIXTURES_PATH / 'tinystories_sample.txt'
    with open(corpus_path, encoding='utf-8') as fp:
        corpus_contents = fp.read()

    actual_ids = custom.encode(corpus_contents)
    expected_ids = reference.encode(
        corpus_contents,
        allowed_special={'<|endoftext|>'},
    )

    assert actual_ids == expected_ids
    assert custom.decode(actual_ids) == corpus_contents
    assert reference.decode(expected_ids) == corpus_contents


def test_encode_special_token_trailing_newlines():
    """Test that encoding and decoding a string with a special token and trailing
    newlines returns the same string.
    """
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>'],
    )
    reference = tiktoken.get_encoding('gpt2')

    corpus_path = FIXTURES_PATH / 'special_token_trailing_newlines.txt'
    with open(corpus_path, encoding='utf-8') as fp:
        corpus_contents = fp.read()

    actual_ids = custom.encode(corpus_contents)
    expected_ids = reference.encode(
        corpus_contents,
        allowed_special={'<|endoftext|>'},
    )

    assert actual_ids == expected_ids
    assert custom.decode(actual_ids) == corpus_contents
    assert reference.decode(expected_ids) == corpus_contents


def test_encode_special_token_double_newline_non_whitespace():
    """Test that encoding and decoding a string with a special token and double newlines
    returns the same string.
    """
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>'],
    )
    reference = tiktoken.get_encoding('gpt2')

    corpus_path = FIXTURES_PATH / 'special_token_double_newlines_non_whitespace.txt'
    with open(corpus_path, encoding='utf-8') as fp:
        corpus_contents = fp.read()

    actual_ids = custom.encode(corpus_contents)
    expected_ids = reference.encode(
        corpus_contents,
        allowed_special={'<|endoftext|>'},
    )

    assert actual_ids == expected_ids
    assert custom.decode(actual_ids) == corpus_contents
    assert reference.decode(expected_ids) == corpus_contents


def test_lazy_encode_tinystories_sample_roundtrip():
    """Test that encoding and decoding the ``tinystories_sample.txt`` fixture using
    ``lazy_encode`` returns the same string.
    """
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    with open(FIXTURES_PATH / 'tinystories_sample.txt', encoding='utf-8') as fp:
        encoded_text = list(lazy_encode(tokenizer, fp))

    with open(FIXTURES_PATH / 'tinystories_sample.txt', encoding='utf-8') as fp:
        corpus_contents = fp.read()

    assert tokenizer.decode(encoded_text) == corpus_contents


def test_lazy_encode_tinystories_matches_tiktoken():
    """Test that encoding and decoding the ``tinystories_sample.txt`` fixture using
    ``lazy_encode`` matches tiktoken.
    """
    custom = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
        special_tokens=['<|endoftext|>'],
    )
    reference = tiktoken.get_encoding('gpt2')

    corpus_path = FIXTURES_PATH / 'tinystories_sample.txt'
    with open(corpus_path, encoding='utf-8') as fp:
        corpus_contents = fp.read()

    expected_ids = reference.encode(
        corpus_contents,
        allowed_special={'<|endoftext|>'},
    )

    with open(FIXTURES_PATH / 'tinystories_sample.txt', encoding='utf-8') as fp:
        actual_ids = list(lazy_encode(custom, fp))

    assert actual_ids == expected_ids
    assert custom.decode(actual_ids) == corpus_contents
    assert reference.decode(expected_ids) == corpus_contents


def test_lazy_encode_memory_usage():
    """Test that encoding a file line by line stays under the memory limit."""
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    with open(FIXTURES_PATH / 'tinystories_sample_5M.txt', encoding='utf-8') as fp:
        lines = itertools.islice(fp, MEMORY_TEST_LINES)
        # Count the IDs, since a list of them would dominate the peak.
        num_ids, peak = measure_peak_memory(
            lambda: sum(1 for _ in lazy_encode(tokenizer, lines))
        )

    assert num_ids > 0
    assert peak < MEMORY_LIMIT


def test_encode_memory_usage():
    """Test that encoding a file at once exceeds the memory limit.

    ``encode`` is not expected to be memory efficient. This also checks that the limit
    is low enough to tell the two approaches apart.
    """
    tokenizer = get_tokenizer_from_files(
        vocab_path=VOCAB_PATH,
        merges_path=MERGES_PATH,
    )

    with open(FIXTURES_PATH / 'tinystories_sample_5M.txt', encoding='utf-8') as fp:
        contents = ''.join(itertools.islice(fp, MEMORY_TEST_LINES))

    ids, peak = measure_peak_memory(lambda: tokenizer.encode(contents))

    assert len(ids) > 0
    assert peak > MEMORY_LIMIT
