"""Rate 1/2 convolutional code with a Viterbi decoder (hard and soft decision).

The default code is the classic constraint length K=3 code with generators 7 and 5
(octal), i.e. g1 = 1 + D + D^2 and g2 = 1 + D^2. Free distance 5.

Data is sent in frames. Each frame ends with K-1 zero "tail" bits so the encoder
returns to state 0 and the decoder knows where every path must end.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ConvCode:
    generators: tuple[int, ...] = (0o7, 0o5)
    k: int = 3  # constraint length

    @property
    def n_states(self) -> int:
        return 1 << (self.k - 1)

    @property
    def n_out(self) -> int:
        return len(self.generators)

    def rate(self, frame_bits: int) -> float:
        """Effective rate including the tail bits."""
        return frame_bits / ((frame_bits + self.k - 1) * self.n_out)

    def trellis(self):
        """next_state[s, b] and output[s, b, :] for state s and input bit b.

        The register holds the newest bit in the most significant position:
        register = (b << (k-1)) | s, and the next state drops the oldest bit.
        """
        ns = np.zeros((self.n_states, 2), dtype=np.int64)
        out = np.zeros((self.n_states, 2, self.n_out), dtype=np.uint8)
        for s in range(self.n_states):
            for b in (0, 1):
                reg = (b << (self.k - 1)) | s
                ns[s, b] = reg >> 1
                for j, g in enumerate(self.generators):
                    out[s, b, j] = bin(reg & g).count("1") % 2
        return ns, out


def encode(bits: np.ndarray, code: ConvCode = ConvCode()) -> np.ndarray:
    """Encode one frame (tail bits are added here)."""
    ns, out = code.trellis()
    state = 0
    coded = []
    for b in np.concatenate([bits.astype(np.int64), np.zeros(code.k - 1, dtype=np.int64)]):
        coded.append(out[state, b])
        state = ns[state, b]
    return np.concatenate(coded).astype(np.uint8)


def encode_frames(bits: np.ndarray, frame_bits: int, code: ConvCode = ConvCode()) -> np.ndarray:
    frames = bits.reshape(-1, frame_bits)
    return np.vstack([encode(f, code) for f in frames])


def viterbi_decode(received: np.ndarray, frame_bits: int, code: ConvCode = ConvCode(), soft: bool = True) -> np.ndarray:
    """Decode many frames at once.

    received: shape (frames, (frame_bits + k - 1) * n_out).
      soft=True  -> received BPSK values (+1 means bit 0), metric = squared distance
      soft=False -> received hard bits (0/1), metric = Hamming distance
    Returns decoded data bits, shape (frames, frame_bits).

    All frames are processed together as NumPy arrays; only the time steps are a loop.
    """
    next_state, output = code.trellis()
    n_states, n_out = code.n_states, code.n_out
    frames = received.shape[0]
    steps = frame_bits + code.k - 1
    r = received.reshape(frames, steps, n_out).astype(np.float64)

    # For every state, the two (previous state, input bit) pairs that lead into it.
    prev = [[] for _ in range(n_states)]
    for s in range(n_states):
        for b in (0, 1):
            prev[next_state[s, b]].append((s, b))
    prev_state = np.array([[p[0] for p in prev[s]] for s in range(n_states)])
    prev_bit = np.array([[p[1] for p in prev[s]] for s in range(n_states)])
    expected = output[prev_state, prev_bit]  # (n_states, 2, n_out) code bits on each branch
    expected_sym = 1.0 - 2.0 * expected

    inf = 1e18
    metric = np.full((frames, n_states), inf)
    metric[:, 0] = 0.0  # encoder starts in state 0
    choice = np.zeros((steps, frames, n_states), dtype=np.uint8)

    for t in range(steps):
        rt = r[:, t, :][:, None, None, :]  # (frames, 1, 1, n_out)
        if soft:
            branch = ((rt - expected_sym[None]) ** 2).sum(axis=-1)
        else:
            branch = (rt != expected[None]).sum(axis=-1)
        candidates = metric[:, prev_state] + branch  # (frames, n_states, 2)
        best = candidates.argmin(axis=-1)
        choice[t] = best
        metric = np.take_along_axis(candidates, best[..., None], axis=-1)[..., 0]

    # Trace back from state 0 (guaranteed by the tail bits).
    state = np.zeros(frames, dtype=np.int64)
    decoded = np.zeros((frames, steps), dtype=np.uint8)
    idx = np.arange(frames)
    for t in range(steps - 1, -1, -1):
        c = choice[t, idx, state]
        decoded[:, t] = prev_bit[state, c]
        state = prev_state[state, c]
    return decoded[:, :frame_bits]
