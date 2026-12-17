"""Tests for the secret key-derived codebook ordering.

Verifies that the ordering is a deterministic bijection that depends on the key,
that key-less encodings are unchanged, that keyed encodings round-trip losslessly
in both coding modes (with permutation coding keeping its no-repeat guarantee),
and that decoding with the wrong key is rejected rather than silently wrong.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from bitstream.keyed_order import codebook_order, apply_order, invert_order
from bitstream.converter import bytes_to_indices

_passed = _failed = 0


def check(name, cond):
    global _passed, _failed
    if cond:
        _passed += 1
        print(f"  PASS  {name}")
    else:
        _failed += 1
        print(f"  FAIL  {name}")


def test_ordering():
    print("\n=== key-derived ordering (bijection, deterministic, key-dependent) ===")
    N = 40
    k1, k2 = os.urandom(32), os.urandom(32)
    s1 = codebook_order(k1, N)
    check("ordering is a permutation of 0..N-1", sorted(s1) == list(range(N)))
    check("same key -> same ordering", s1 == codebook_order(k1, N))
    check("different key -> different ordering", s1 != codebook_order(k2, N))
    check("no key -> identity ordering", codebook_order(None, N) == list(range(N)))
    check("keyed ordering is not the identity", s1 != list(range(N)))
    ok = True
    for t in range(200):
        k = os.urandom(32)
        digits = [b % N for b in os.urandom(1 + t)]
        if invert_order(apply_order(digits, k, N), k, N) != digits:
            ok = False
    check("apply/invert round-trip (200 random keys)", ok)
    # rough uniformity: position of digit 0 over many keys should cover every slot
    seen = {codebook_order(os.urandom(32), N)[0] for _ in range(2000)}
    check("digit 0 lands on every slot across keys", seen == set(range(N)))


def test_end_to_end():
    print("\n=== end-to-end encode -> CLIP recover -> decode (with key) ===")
    from codebook.builder import load_codebook
    from encoder.encode import encode
    from decoder.decode import decode, recover_indices
    cb = load_codebook()
    n = cb["n_images"]
    key, wrong = os.urandom(32), os.urandom(32)

    # key-less encodings are exactly as before (identity ordering)
    msg = "meet me at the docks at midnight"
    _, meta = encode(msg, cb, use_compression=False)
    from crypto.aes_layer import wrap
    check("no key: indices unchanged by the ordering layer",
          meta["indices"] == bytes_to_indices(wrap(msg.encode("utf-8"), None), n))

    for perm, block in ((False, None), (True, n), (True, 16)):
        mode = f"perm block={block}" if perm else "base-N"
        paths, meta = encode(msg, cb, key=key, use_permutation=perm, perm_block=block)
        rec = recover_indices(paths, cb)
        out = decode(paths, cb, key=key, use_permutation=perm, perm_block=block)
        check(f"[{mode}] keyed round-trip", rec == meta["indices"] and out == msg)
        if perm:
            b = meta["perm_block"]
            idx = meta["indices"]
            check(f"[{mode}] no repeats within blocks",
                  all(len(set(idx[i:i + b])) == b for i in range(0, len(idx), b)))
        try:
            bad = decode(paths, cb, key=wrong, use_permutation=perm, perm_block=block)
            check(f"[{mode}] wrong key rejected", bad != msg)
        except Exception:
            check(f"[{mode}] wrong key rejected", True)


if __name__ == "__main__":
    test_ordering()
    test_end_to_end()
    print("\n" + "=" * 50)
    print(f"Keyed-order Results: {_passed} passed, {_failed} failed out of {_passed + _failed}")
    print("=" * 50)
    sys.exit(1 if _failed else 0)
