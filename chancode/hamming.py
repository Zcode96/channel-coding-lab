"""Hamming (7,4) code: 4 data bits + 3 parity bits, corrects any single bit error."""

from __future__ import annotations

import numpy as np

# Systematic form: codeword = [d1 d2 d3 d4 p1 p2 p3]
P = np.array([[1, 1, 0], [1, 0, 1], [0, 1, 1], [1, 1, 1]], dtype=np.uint8)
G = np.hstack([np.eye(4, dtype=np.uint8), P])          # generator matrix, 4 x 7
H = np.hstack([P.T, np.eye(3, dtype=np.uint8)])        # parity-check matrix, 3 x 7

# Each column of H is a different non-zero 3-bit pattern, so the syndrome of a
# single-bit error points straight at the bit that flipped.
SYNDROME_TO_POSITION = {tuple(H[:, i]): i for i in range(7)}

RATE = 4 / 7


def encode(bits: np.ndarray) -> np.ndarray:
    if bits.size % 4:
        raise ValueError("number of bits must be a multiple of 4")
    return (bits.reshape(-1, 4) @ G % 2).astype(np.uint8).ravel()


def syndromes(codewords: np.ndarray) -> np.ndarray:
    return (codewords.reshape(-1, 7) @ H.T % 2).astype(np.uint8)


def decode(received: np.ndarray) -> np.ndarray:
    """Hard-decision syndrome decoding. Returns the corrected 4 data bits per block."""
    if received.size % 7:
        raise ValueError("number of bits must be a multiple of 7")
    blocks = received.reshape(-1, 7).copy()
    syn = syndromes(blocks)
    for i in np.flatnonzero(syn.any(axis=1)):
        blocks[i, SYNDROME_TO_POSITION[tuple(syn[i])]] ^= 1
    return blocks[:, :4].ravel()
