import json
import pickle
import time

import dnnlpy.cs336.assignment1.adapters as adapters
from dnnlpy.tokenizers.bpe.utils import unicode_to_bytes as u2b

from .conftest import FIXTURES_PATH, SNAPSHOT_PATH


def test_train_bpe():
    """Test that the learned vocab and merges match the reference files."""
    tokenizer = adapters.run_train_bpe(
        input_path=FIXTURES_PATH / 'corpus.en.txt',
        vocab_size=500,
        special_tokens=['<|endoftext|>'],
        num_workers=1,
    )

    # The reference files store token bytes as strings using the GPT-2 byte-to-Unicode
    # mapping. Convert them back to the original bytes.
    reference_merges_path = FIXTURES_PATH / 'train-bpe-reference-merges.txt'
    with open(reference_merges_path, encoding='utf-8') as fp:
        pairs = [line.rstrip().split(' ') for line in fp]
    expected_merges = [(u2b(a), u2b(b)) for a, b in pairs]

    reference_vocab_path = FIXTURES_PATH / 'train-bpe-reference-vocab.json'
    with open(reference_vocab_path, encoding='utf-8') as fp:
        reference_vocab: dict[str, int] = json.load(fp)
    expected_vocab = {idx: u2b(token) for token, idx in reference_vocab.items()}

    assert tokenizer.merges == expected_merges

    # The vocabs could have been constructed differently, so compare the keys and values
    # separately rather than checking that the vocabs match exactly.
    assert set(tokenizer.vocab.keys()) == set(expected_vocab.keys())
    assert set(tokenizer.vocab.values()) == set(expected_vocab.values())


def test_train_bpe_speed():
    """Test that BPE training is relatively efficient.

    Training on this small dataset must take less than 1.5 seconds. This is a pretty
    generous upper bound. The teacher's reference implementation takes 0.38 seconds,
    while the toy implementation takes around 3 seconds.
    """
    start_time = time.perf_counter()
    adapters.run_train_bpe(
        input_path=FIXTURES_PATH / 'corpus.en.txt',
        vocab_size=500,
        special_tokens=['<|endoftext|>'],
        num_workers=1,
    )
    end_time = time.perf_counter()

    assert end_time - start_time < 1.5


def test_train_bpe_special_tokens():
    """Test that special tokens are added to the vocabulary and not merged with other
    tokens.
    """
    tokenizer = adapters.run_train_bpe(
        input_path=FIXTURES_PATH / 'tinystories_sample_5M.txt',
        vocab_size=1000,
        special_tokens=['<|endoftext|>'],
        num_workers=1,
    )

    # Check that no other token contains part of the special token.
    vocab_without_specials = [
        token for token in tokenizer.vocab.values() if token != b'<|endoftext|>'
    ]
    for token in vocab_without_specials:
        assert b'<|' not in token

    # The `snapshot` fixture only supports tensors, so load this snapshot directly.
    snapshot_path = SNAPSHOT_PATH / 'test_train_bpe_special_tokens.pkl'
    with open(snapshot_path, 'rb') as fp:
        expected = pickle.load(fp)

    actual = {
        'vocab_keys': set(tokenizer.vocab.keys()),
        'vocab_values': set(tokenizer.vocab.values()),
        'merges': tokenizer.merges,
    }
    assert actual == expected
