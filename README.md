# channel-coding-lab

A simulation of error-correcting codes over a noisy radio channel. It sends random bits through BPSK modulation and an additive white Gaussian noise (AWGN) channel, decodes them, and plots bit error rate (BER) against Eb/N0 for four schemes:

- Uncoded BPSK (with the theoretical curve as a check)
- Hamming (7,4) block code with syndrome decoding
- Rate 1/2 convolutional code (K=3, generators 7 and 5 octal) with **hard-decision** Viterbi decoding
- The same convolutional code with **soft-decision** Viterbi decoding

Written in Python with NumPy. Everything is implemented from scratch; no communications toolbox is used.

![BER curves](results/ber_curves.png)

## What the results show

From `results/ber.csv` (200,000 bits per point, seed 0):

| Eb/N0 | Uncoded | Hamming (7,4) | Conv. hard | Conv. soft |
| ---: | ---: | ---: | ---: | ---: |
| 4 dB | 1.3e-2 | 1.6e-2 | 1.2e-2 | 6.8e-4 |
| 6 dB | 2.4e-3 | 2.5e-3 | 7.2e-4 | 5.0e-6 |
| 8 dB | 2.3e-4 | 2.0e-4 | 5.0e-6 | 0 (no errors seen) |

- The simulated uncoded curve sits on the theoretical curve Pb = Q(√(2Eb/N0)), which checks the channel model.
- **Hamming (7,4) barely helps here.** It spends 3 parity bits per 4 data bits, so each transmitted bit gets less energy (rate 4/7). With hard decisions, correcting one error per block only just makes up for that.
- **Soft decisions are worth about 2 dB.** Keeping the received voltages instead of rounding them to 0/1 lets the Viterbi decoder weigh how confident each bit is.
- The soft-decision convolutional code reaches a BER of about 1e-5 at roughly 6 dB, where uncoded BPSK needs about 9.6 dB: a coding gain of more than 3 dB.

## How it works

- **Fair comparison with Eb/N0.** Noise is set from the energy per *information* bit. A rate R code sends 1/R symbols per bit, so each symbol gets energy R·Eb and the noise variance is 1/(2·R·Eb/N0). (`chancode/channel.py`)
- **Hamming (7,4).** Generator matrix G = [I | P] and parity-check matrix H = [Pᵀ | I]. Every column of H is a different non-zero 3-bit pattern, so a single error's syndrome names its position. (`chancode/hamming.py`)
- **Convolutional code and Viterbi.** The trellis is built from the generator polynomials. The decoder keeps the best path into each of the 4 states at every step (add, compare, select), using Hamming distance for hard input and squared Euclidean distance for soft input, then traces back from state 0. Data is sent in 200-bit frames ending with 2 zero tail bits. All frames are decoded together as NumPy arrays, so the only Python loop is over time steps. (`chancode/convolutional.py`)

## How to run

Requires Python 3.10+.

```bash
pip install -r requirements.txt
python -m chancode                       # 0 to 8 dB, 200,000 bits per point, takes a few seconds
python -m chancode --bits 1000000 --max 10 --step 0.5
```

Results go to `results/ber.csv` and `results/ber_curves.png`. A BER of 0 means no errors were seen in that many bits, so the true value is below about 1/bits.

## Tests

```bash
pip install pytest
pytest -q
```

Tests check the theoretical BER against textbook values, the noise power, that every Hamming codeword has a zero syndrome and minimum distance 3, that every single-bit error is corrected, the convolutional encoder against a worked example (1011 → 11 10 00 01 01 11), noiseless and two-error Viterbi decoding, that simulated uncoded BER matches theory, and that soft Viterbi gives at least a 10x improvement at 5 dB.

## Project structure

```
chancode/channel.py         BPSK, AWGN, theoretical BER
chancode/hamming.py         Hamming (7,4) encoder and decoder
chancode/convolutional.py   convolutional encoder, batched Viterbi decoder
chancode/simulate.py        Monte Carlo BER for each scheme
chancode/cli.py             runs the sweep, writes CSV and plot
```

## Possible next steps

- Rayleigh fading channel and interleaving
- Larger codes (K=7, generators 171 and 133, as used in 802.11 and satellite links)
- Puncturing to reach rate 2/3 and 3/4
- Compare with the union bound for the convolutional code

## License

MIT
