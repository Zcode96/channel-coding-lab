"""python -m chancode [--bits N] [--min 0] [--max 8] [--step 1]"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from .channel import ber_bpsk_theory
from .simulate import run


def plot(ebn0: np.ndarray, results: dict[str, np.ndarray], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 5))
    fine = np.linspace(ebn0.min(), ebn0.max(), 200)
    ax.semilogy(fine, ber_bpsk_theory(fine), "k--", lw=1, label="Uncoded BPSK (theory)")
    for (name, ber), marker in zip(results.items(), "osd^v"):
        mask = ber > 0  # zero errors can't be drawn on a log axis
        ax.semilogy(ebn0[mask], ber[mask], marker=marker, label=name)
    ax.set_xlabel("Eb/N0 (dB)")
    ax.set_ylabel("Bit error rate")
    ax.set_title("BER of error-correcting codes over an AWGN channel")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="chancode", description="Simulate BER of channel codes over AWGN.")
    p.add_argument("--bits", type=int, default=200_000, help="information bits per Eb/N0 point")
    p.add_argument("--min", type=float, default=0.0)
    p.add_argument("--max", type=float, default=8.0)
    p.add_argument("--step", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", type=Path, default=Path("results"))
    args = p.parse_args(argv)

    ebn0 = np.arange(args.min, args.max + args.step / 2, args.step)
    start = time.time()
    results = run(ebn0, args.bits, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    names = list(results)
    print(f"{'Eb/N0 dB':>8}  " + "  ".join(f"{n:>24}" for n in names))
    with open(args.out / "ber.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["ebn0_db", "theory_uncoded"] + names)
        for i, e in enumerate(ebn0):
            row = [results[n][i] for n in names]
            w.writerow([f"{e:g}", f"{ber_bpsk_theory(e):.3e}"] + [f"{v:.3e}" for v in row])
            print(f"{e:>8g}  " + "  ".join(f"{v:>24.2e}" for v in row))
    plot(ebn0, results, args.out / "ber_curves.png")
    print(f"\nSaved {args.out / 'ber.csv'} and {args.out / 'ber_curves.png'} ({time.time() - start:.1f}s, {args.bits:,} bits per point)")
    print("Note: a BER of 0 means no errors were seen; it is below about 1/bits, not truly zero.")
    return 0
