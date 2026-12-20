"""Evaluation of the secret key-derived codebook ordering (bitstream/keyed_order.py).

Measures, with a fresh random 256-bit key per message:
  1. Keyed robustness: exact reconstruction under representative channel attacks,
     for base-N and permutation (B=8) coding.
  2. Wrong-key rejection: decoding with a different key must be rejected.
  3. Keyless adversary: an adversary who holds the codebook and observes the image
     sequence but not the key reads the identity ordering; digit agreement with the
     true coded digits and message-recovery rate are measured.
  4. Key sensitivity: fraction of sequence positions that change when the same
     message is encoded under two different keys.
  5. Cost of deriving the ordering.

Attacks use the fast path of _common: each of the N codebook images is attacked
once, and the received slot of every codebook image is its CLIP nearest neighbour.
Run:  python evaluation/keyed_order_study.py
"""

import json
import os
import random
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import evaluation._common as C
from bitstream.converter import (
    message_to_bytes, compress, decompress, bytes_to_indices, indices_to_bytes,
    bytes_to_perm_indices, perm_indices_to_bytes,
)
from bitstream.keyed_order import apply_order, invert_order, codebook_order
from crypto.aes_layer import wrap, unwrap

ATTACKS = ["No attack (baseline)", "JPEG 50%", "JPEG 20%", "Gaussian σ=20",
           "Resize 25%", "Crop 60%", "PNG→WebP 80"]
MSGS_PER_ATTACK = 40


def encode_slots(msg, key, n, perm):
    framed = wrap(compress(message_to_bytes(msg)), key)
    digits = bytes_to_perm_indices(framed, n, 8) if perm else bytes_to_indices(framed, n)
    return digits, apply_order(digits, key, n)


def decode_slots(slots, key, n, perm):
    digits = invert_order(slots, key, n)
    framed = perm_indices_to_bytes(digits, n, 8) if perm else indices_to_bytes(digits, n)
    return decompress(unwrap(framed, key)).decode("utf-8")


def try_decode(slots, key, n, perm):
    try:
        return decode_slots(slots, key, n, perm)
    except Exception:
        return None


def run():
    C.banner("Keyed codebook ordering study")
    cb = C.get_codebook()
    n = cb["n_images"]
    rng = random.Random(C.SEED)
    out = {"n": n}

    # 1. robustness with a key
    suite = dict(C.attack_suite())
    rob = {}
    for name in ATTACKS:
        att = C.attacked_source_embeddings(cb, suite[name])
        recv_slot = np.argmax(att @ cb["embeddings"].T, axis=1)  # slot s -> received slot
        row = {}
        for perm in (False, True):
            ok = 0
            for _ in range(MSGS_PER_ATTACK):
                msg = C.random_message(rng.randint(20, 200), rng)
                key = os.urandom(32)
                _, slots = encode_slots(msg, key, n, perm)
                received = [int(recv_slot[s]) for s in slots]
                ok += try_decode(received, key, n, perm) == msg
            row["perm8" if perm else "baseN"] = 100.0 * ok / MSGS_PER_ATTACK
        rob[name] = row
        print(f"  {name:22s} base-N {row['baseN']:6.2f}%  perm(B=8) {row['perm8']:6.2f}%")
    out["robustness"] = rob

    # 2-4. key tests on a clean channel (codec level, no CLIP needed)
    trials = 500
    rejected = agree = total_digits = adv_ok = changed = changed_tot = 0
    for _ in range(trials):
        msg = C.random_message(rng.randint(20, 200), rng)
        key, other = os.urandom(32), os.urandom(32)
        digits, slots = encode_slots(msg, key, n, False)
        # wrong key
        rejected += try_decode(slots, other, n, False) != msg
        # keyless adversary reading the identity ordering
        agree += sum(a == b for a, b in zip(slots, digits))
        total_digits += len(digits)
        adv_ok += try_decode(slots, None, n, False) == msg
        # key sensitivity: same message, second key (same AES IV source differs,
        # so compare the ordering layer alone on the same digits)
        alt = apply_order(digits, other, n)
        changed += sum(a != b for a, b in zip(slots, alt))
        changed_tot += len(slots)
    out["wrong_key_rejection_pct"] = 100.0 * rejected / trials
    out["keyless_digit_agreement_pct"] = 100.0 * agree / total_digits
    out["keyless_message_recovery_pct"] = 100.0 * adv_ok / trials
    out["key_sensitivity_pct"] = 100.0 * changed / changed_tot
    out["trials"] = trials
    print(f"  wrong-key rejection     : {out['wrong_key_rejection_pct']:.1f}% ({trials} trials)")
    print(f"  keyless digit agreement : {out['keyless_digit_agreement_pct']:.2f}% (chance {100/n:.2f}%)")
    print(f"  keyless message recovery: {out['keyless_message_recovery_pct']:.1f}%")
    print(f"  positions changed by key: {out['key_sensitivity_pct']:.2f}%")

    # 5. cost of deriving sigma
    t0 = time.perf_counter()
    reps = 2000
    for _ in range(reps):
        codebook_order(os.urandom(32), n)
    out["derive_us"] = 1e6 * (time.perf_counter() - t0) / reps
    print(f"  ordering derivation     : {out['derive_us']:.1f} µs per key")

    os.makedirs(C.OUT_DIR, exist_ok=True)
    path = os.path.join(C.OUT_DIR, "keyed_order_study.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
    print(f"  saved -> {path}")
    return out


if __name__ == "__main__":
    run()
