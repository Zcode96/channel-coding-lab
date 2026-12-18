"""BPSK modulation and the AWGN channel."""

from __future__ import annotations

import math

import numpy as np


def bpsk_modulate(bits: np.ndarray) -> np.ndarray:
    """0 -> +1, 1 -> -1 (unit energy per symbol)."""
    return 1.0 - 2.0 * bits.astype(np.float64)


def bpsk_hard_decision(received: np.ndarray) -> np.ndarray:
    return (received < 0).astype(np.uint8)


def awgn(symbols: np.ndarray, ebn0_db: float, code_rate: float, rng: np.random.Generator) -> np.ndarray:
    """Add white Gaussian noise for a given Eb/N0.

    Each coded symbol carries `code_rate` information bits, so the energy per symbol is
    Es = R * Eb. With Es = 1 the noise variance per real dimension is N0/2 = 1 / (2 R Eb/N0).
    Using Eb/N0 (energy per *information* bit) is what makes coded and uncoded systems
    comparable: a code has to earn back the extra symbols it sends.
    """
    ebn0 = 10 ** (ebn0_db / 10)
    sigma = math.sqrt(1.0 / (2.0 * code_rate * ebn0))
    return symbols + sigma * rng.standard_normal(symbols.shape)


def ber_bpsk_theory(ebn0_db: float | np.ndarray) -> np.ndarray:
    """Uncoded BPSK in AWGN: Pb = Q(sqrt(2 Eb/N0)) = 0.5 * erfc(sqrt(Eb/N0))."""
    ebn0 = 10 ** (np.asarray(ebn0_db, dtype=float) / 10)
    return 0.5 * np.vectorize(math.erfc)(np.sqrt(ebn0))
