from functools import lru_cache

__all__ = [
    'bytes_to_unicode',
    'unicode_to_bytes',
]

# The initial alphabet of single-byte tokens, used for pre-tokenization.
BYTE_ALPHABET = tuple(bytes([b]) for b in range(256))

# The GPT-2 pre-tokenization pattern, which keeps a leading space as part of the word.
GPT2_PATTERN = (
    r"'(?:[sdmt]|ll|ve|re)"  # English contractions
    r'| ?\p{L}+'  # Letters
    r'| ?\p{N}+'  # Numbers
    r'| ?[^\s\p{L}\p{N}]+'  # Symbols and punctuation
    r'|\s+(?!\S)'  # Whitespace not followed by a non-whitespace character
    r'|\s+'  # Remaining whitespace
)


def _create_b2u_mapping() -> dict[int, str]:
    """Create a mapping from byte values (0-255) to Unicode characters."""
    byte_encoder = {
        byte: chr(codepoint)
        for byte, codepoint in [
            *[(byte, byte) for byte in range(ord('!'), ord('~') + 1)],
            *[(byte, byte) for byte in range(ord('¡'), ord('¬') + 1)],
            *[(byte, byte) for byte in range(ord('®'), ord('ÿ') + 1)],
        ]
    }

    next_codepoint = 256
    for byte in range(256):
        if byte not in byte_encoder:
            byte_encoder[byte] = chr(next_codepoint)
            next_codepoint += 1

    return byte_encoder


BYTES_TO_UNICODE = _create_b2u_mapping()
UNICODE_TO_BYTES = {char: byte for byte, char in BYTES_TO_UNICODE.items()}


@lru_cache(maxsize=1024)
def bytes_to_unicode(data: bytes) -> str:
    """Convert bytes to a Unicode string using the custom mapping."""
    return ''.join(BYTES_TO_UNICODE[byte] for byte in data)


@lru_cache(maxsize=1024)
def unicode_to_bytes(text: str) -> bytes:
    """Convert a Unicode string to bytes using the custom mapping."""
    return bytes(UNICODE_TO_BYTES[char] for char in text)


@lru_cache(maxsize=65536)
def word_to_tokens(word: str) -> tuple[bytes, ...]:
    """Convert a word (string) to a tuple of bytes using UTF-8 encoding."""
    return tuple(map(BYTE_ALPHABET.__getitem__, word.encode('utf-8')))
