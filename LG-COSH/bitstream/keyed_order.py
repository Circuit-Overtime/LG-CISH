"""Key-derived secret ordering of the codebook.

Sender and receiver share the codebook *images*, but the assignment of images to
coding digits is a secret permutation sigma of {0..N-1} derived from the key:

    coded digit d  --sigma-->  codebook slot sigma[d]   (encoder, after coding)
    codebook slot s --sigma^-1-->  coded digit d         (decoder, before decoding)

Without the key an adversary who holds the codebook still does not know which
image stands for which digit, which is what makes the "N! codebook orderings"
term of the keyspace real. sigma is a bijection, so the channel stays lossless and
permutation (Lehmer) coding keeps its no-repeat-within-a-block guarantee.

The ordering key is derived from the shared key with HMAC-SHA256 under its own
domain label, so it is independent of the AES-256 encryption key use. The shuffle
is a Fisher-Yates driven by an HMAC-SHA256 counter-mode stream with rejection
sampling (no modulo bias). With no key, the identity ordering is used, so key-less
encodings are unchanged.
"""

import hashlib
import hmac

_DOMAIN = b"LG-CISH-codebook-order-v1"


def _stream(seed: bytes):
    """Deterministic pseudo-random byte stream: HMAC-SHA256(seed, counter)."""
    counter = 0
    while True:
        block = hmac.new(seed, counter.to_bytes(8, "big"), hashlib.sha256).digest()
        yield from block
        counter += 1


def _randbelow(bound: int, stream) -> int:
    """Uniform integer in [0, bound) from the byte stream (rejection sampling)."""
    if bound <= 1:
        return 0
    nbytes = (bound.bit_length() + 7) // 8
    limit = (256 ** nbytes) - (256 ** nbytes) % bound  # largest multiple of bound
    while True:
        r = int.from_bytes(bytes(next(stream) for _ in range(nbytes)), "big")
        if r < limit:
            return r % bound


def codebook_order(key: bytes | None, n: int) -> list[int]:
    """Secret permutation sigma of range(n) derived from key (identity if key is None)."""
    sigma = list(range(n))
    if key is None:
        return sigma
    seed = hmac.new(key, _DOMAIN + n.to_bytes(4, "big"), hashlib.sha256).digest()
    stream = _stream(seed)
    for i in range(n - 1, 0, -1):          # Fisher-Yates
        j = _randbelow(i + 1, stream)
        sigma[i], sigma[j] = sigma[j], sigma[i]
    return sigma


def apply_order(indices: list[int], key: bytes | None, n: int) -> list[int]:
    """Encoder side: coded digits -> secret codebook slots."""
    if key is None:
        return list(indices)
    sigma = codebook_order(key, n)
    return [sigma[d] for d in indices]


def invert_order(indices: list[int], key: bytes | None, n: int) -> list[int]:
    """Decoder side: recovered codebook slots -> coded digits."""
    if key is None:
        return list(indices)
    sigma = codebook_order(key, n)
    inv = [0] * n
    for d, s in enumerate(sigma):
        inv[s] = d
    return [inv[s] for s in indices]
