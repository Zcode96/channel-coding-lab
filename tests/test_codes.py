import itertools

import numpy as np
import pytest

from chancode import convolutional as conv
from chancode import hamming
from chancode.channel import awgn, ber_bpsk_theory, bpsk_hard_decision, bpsk_modulate
from chancode.simulate import ber_convolutional, ber_uncoded

ALL_NIBBLES = np.array(list(itertools.product([0, 1], repeat=4)), dtype=np.uint8)


def test_bpsk_round_trip():
    bits = np.array([0, 1, 1, 0], dtype=np.uint8)
    assert np.array_equal(bpsk_hard_decision(bpsk_modulate(bits)), bits)


def test_theory_matches_textbook_values():
    # Pb for BPSK at 0 dB is about 0.0786, at 9.6 dB about 1e-5.
    assert ber_bpsk_theory(0.0) == pytest.approx(0.0786, rel=0.01)
    assert ber_bpsk_theory(9.6) == pytest.approx(1e-5, rel=0.1)


def test_awgn_noise_power():
    rng = np.random.default_rng(0)
    noise = awgn(np.zeros(200_000), ebn0_db=3.0, code_rate=0.5, rng=rng)
    expected_var = 1 / (2 * 0.5 * 10 ** 0.3)
    assert noise.var() == pytest.approx(expected_var, rel=0.02)


def test_hamming_codewords_have_zero_syndrome():
    codewords = hamming.encode(ALL_NIBBLES.ravel())
    assert not hamming.syndromes(codewords).any()


def test_hamming_minimum_distance_is_3():
    cw = hamming.encode(ALL_NIBBLES.ravel()).reshape(16, 7)
    weights = cw[1:].sum(axis=1)  # linear code: min distance = min non-zero weight
    assert weights.min() == 3


def test_hamming_corrects_every_single_bit_error():
    for nibble in ALL_NIBBLES:
        cw = hamming.encode(nibble)
        for pos in range(7):
            corrupted = cw.copy()
            corrupted[pos] ^= 1
            assert np.array_equal(hamming.decode(corrupted), nibble)


def test_hamming_rejects_bad_lengths():
    with pytest.raises(ValueError):
        hamming.encode(np.zeros(5, dtype=np.uint8))


def test_conv_encoder_known_output():
    # Input 1011 with the (7,5) code and two tail zeros gives 11 10 00 01 01 11.
    out = conv.encode(np.array([1, 0, 1, 1], dtype=np.uint8))
    assert "".join(map(str, out)) == "111000010111"


def test_viterbi_decodes_noiseless_frames():
    rng = np.random.default_rng(1)
    bits = rng.integers(0, 2, (5, 50), dtype=np.uint8)
    coded = conv.encode_frames(bits.ravel(), 50)
    assert np.array_equal(conv.viterbi_decode(coded, 50, soft=False), bits)
    assert np.array_equal(conv.viterbi_decode(bpsk_modulate(coded), 50, soft=True), bits)


def test_viterbi_corrects_two_spread_out_errors():
    # Free distance 5 means two errors far apart are always corrected.
    rng = np.random.default_rng(2)
    bits = rng.integers(0, 2, (1, 40), dtype=np.uint8)
    coded = conv.encode_frames(bits.ravel(), 40)
    coded[0, 5] ^= 1
    coded[0, 60] ^= 1
    assert np.array_equal(conv.viterbi_decode(coded, 40, soft=False), bits)


def test_simulated_uncoded_ber_matches_theory():
    rng = np.random.default_rng(3)
    assert ber_uncoded(400_000, 4.0, rng) == pytest.approx(float(ber_bpsk_theory(4.0)), rel=0.05)


def test_soft_viterbi_beats_uncoded_at_5db():
    rng = np.random.default_rng(4)
    coded = ber_convolutional(100_000, 5.0, rng, soft=True)
    assert coded < float(ber_bpsk_theory(5.0)) / 10
