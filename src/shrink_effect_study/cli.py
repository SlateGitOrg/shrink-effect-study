"""Command line entry point: ``shrink-effect-study report``."""

from __future__ import annotations

import argparse
import sys

from .attgt import CONTROLS
from .report import analyze, format_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="shrink-effect-study",
        description="Effect of self-checkout on store shrink by group-time DiD.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="simulate a rollout and print the full analysis")
    rep.add_argument("--seed", type=int, default=11, help="simulation and bootstrap seed")
    rep.add_argument(
        "--control",
        choices=CONTROLS,
        default="not_yet",
        help="control group for ATT(g, t) (default: not_yet)",
    )
    rep.add_argument(
        "--pretrend",
        action="store_true",
        help="inject a pre-trend into the last cohort (parallel trends fails)",
    )
    rep.add_argument("--boot", type=int, default=999, help="bootstrap draws (default: 999)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "report":
        analysis = analyze(
            seed=args.seed, control=args.control, pretrend=args.pretrend, n_boot=args.boot
        )
        sys.stdout.write(format_report(analysis) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
