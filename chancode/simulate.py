"""Monte Carlo bit error rate simulation for each scheme."""

from __future__ import annotations

import numpy as np

from . import convolutional as conv
from . import hamming
from .channel import awgn, bpsk_hard_decision, bpsk_modulate

FRAME_BITS = 200


def ber_uncoded(n_bits: int, ebn0_db: float, rng) -> float:
    bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
    rx = awgn(bpsk_modulate(bits), ebn0_db, 1.0, rng)
    return float(np.mean(bpsk_hard_decision(rx) != bits))


def ber_hamming(n_bits: int, ebn0_db: float, rng) -> float:
    n_bits -= n_bits % 4
    bits = rng.integers(0, 2, n_bits, dtype=np.uint8)
    rx = awgn(bpsk_modulate(hamming.encode(bits)), ebn0_db, hamming.RATE, rng)
    return float(np.mean(hamming.decode(bpsk_hard_decision(rx)) != bits))


def ber_convolutional(n_bits: int, ebn0_db: float, rng, soft: bool, code: conv.ConvCode = conv.ConvCode()) -> float:
    frames = max(1, n_bits // FRAME_BITS)
    bits = rng.integers(0, 2, (frames, FRAME_BITS), dtype=np.uint8)
    coded = conv.encode_frames(bits.ravel(), FRAME_BITS, code)
    rx = awgn(bpsk_modulate(coded), ebn0_db, code.rate(FRAME_BITS), rng)
    if not soft:
        rx = bpsk_hard_decision(rx)
    decoded = conv.viterbi_decode(rx, FRAME_BITS, code, soft=soft)
    return float(np.mean(decoded != bits))


SCHEMES = {
    "Uncoded BPSK": lambda n, e, rng: ber_uncoded(n, e, rng),
    "Hamming (7,4)": lambda n, e, rng: ber_hamming(n, e, rng),
    "Conv. K=3, hard Viterbi": lambda n, e, rng: ber_convolutional(n, e, rng, soft=False),
    "Conv. K=3, soft Viterbi": lambda n, e, rng: ber_convolutional(n, e, rng, soft=True),
}


def run(ebn0_range: np.ndarray, n_bits: int, seed: int = 0) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {name: np.array([fn(n_bits, e, rng) for e in ebn0_range]) for name, fn in SCHEMES.items()}
