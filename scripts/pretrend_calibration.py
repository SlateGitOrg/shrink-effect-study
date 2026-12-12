"""Empirical size and power of the pre-trend test over many seeds.

    python scripts/pretrend_calibration.py [n_panels]

Size is the rejection rate at the 5% level on panels simulated as designed; power is the rate
on panels with the injected pre-trend. Both use the never-treated control group.
"""

from __future__ import annotations

import sys

import numpy as np

from shrink_effect_study.attgt import estimate_attgt
from shrink_effect_study.inference import pretrend_wald
from shrink_effect_study.simulate import simulate_rollout


def rejection_rate(seeds: range, pretrend: bool) -> float:
    p = [
        pretrend_wald(estimate_attgt(simulate_rollout(s, pretrend=pretrend), "never")).p_value
        for s in seeds
    ]
    return float(np.mean(np.array(p) < 0.05))


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    size = rejection_rate(range(5000, 5000 + n), pretrend=False)
    power = rejection_rate(range(7000, 7000 + n), pretrend=True)
    se = np.sqrt(size * (1 - size) / n)
    print(f"panels per arm: {n}")
    print(f"size  (nominal 0.05): {size:.3f} (Monte Carlo se {se:.3f})")
    print(f"power (injected drift): {power:.3f}")


if __name__ == "__main__":
    main()
