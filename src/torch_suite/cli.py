"""The ``torch-suite`` command."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

from torch_suite import __version__, report
from torch_suite.catalog import BY_ID, SPECS, Spec
from torch_suite.runner import (
    EXIT_INTERRUPTED,
    EXIT_NOT_CHECKED,
    EXIT_OK,
    Options,
    exit_code,
    run_all,
)

EXIT_CODES = """\
exit codes:
  0  every test that ran passed (some may have been skipped)
  1  at least one test failed
  2  the command line was wrong
  3  nothing was checked: hardware that you asked for is missing, or every test was skipped
"""


def _positive(text: str) -> float:
    value = float(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be more than 0")
    return value


def _count(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be 1 or more")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="torch-suite",
        description="Check that PyTorch works correctly on this machine.",
        epilog=EXIT_CODES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"torch-suite {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    listing = commands.add_parser("list", help="show all tests")
    listing.add_argument("--json", action="store_true", help="print JSON")

    explain = commands.add_parser(
        "explain", help="say what a test checks, what a pass means and what to do if it fails"
    )
    explain.add_argument("test", nargs="*", metavar="TEST", help="test names (default: all)")

    run = commands.add_parser(
        "run",
        help="run tests",
        description="Run tests. Without a name or --all, the quick set runs.",
        epilog=EXIT_CODES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    run.add_argument("test", nargs="*", metavar="TEST", help="names from 'torch-suite list'")
    chosen = run.add_mutually_exclusive_group()
    chosen.add_argument("--quick", action="store_true", help="run the quick set (the default)")
    chosen.add_argument("--all", action="store_true", help="run every test")
    run.add_argument("--json", metavar="FILE", help="write the results as JSON ('-' for stdout)")
    run.add_argument("--report", metavar="FILE", help="write a readable report as Markdown")
    run.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="auto uses GPUs if PyTorch sees any (default: auto)",
    )
    run.add_argument(
        "--require-gpus",
        type=_count,
        metavar="N",
        help="stop with exit code 3 if PyTorch sees fewer than N GPUs",
    )
    run.add_argument(
        "--nproc",
        type=_count,
        metavar="N",
        help="processes for distributed tests (default: one per GPU, or 2 on the CPU)",
    )
    run.add_argument(
        "--timeout", type=_positive, metavar="S", help="seconds before a test counts as hanging"
    )
    run.add_argument(
        "--stress-seconds",
        type=_positive,
        default=20.0,
        metavar="S",
        help="how long 'stress' runs (default: 20)",
    )
    run.add_argument("--workdir", type=Path, metavar="DIR", help="folder for temporary files")
    return parser


def _select(names: Sequence[str], everything: bool, parser: argparse.ArgumentParser) -> list[Spec]:
    unknown = [name for name in names if name not in BY_ID]
    if unknown:
        parser.error(f"unknown test: {', '.join(unknown)}. Names: {', '.join(BY_ID)}")
    if names:
        return [spec for spec in SPECS if spec.id in names]
    return [spec for spec in SPECS if everything or spec.quick]


def _list(as_json: bool) -> int:
    if as_json:
        rows = [
            {
                "id": spec.id,
                "title": spec.title,
                "quick": spec.quick,
                "needs_gpu": spec.needs_gpu,
                "kind": spec.kind,
                "checks": spec.checks,
                "pass_means": spec.pass_means,
                "on_failure": list(spec.on_failure),
            }
            for spec in SPECS
        ]
        print(json.dumps(rows, indent=2))
        return EXIT_OK
    for spec in SPECS:
        notes = ["quick" if spec.quick else "only with --all"]
        if spec.needs_gpu:
            notes.append("needs a GPU")
        print(f"{spec.id:<19} {spec.title:<37} {', '.join(notes)}")
    return EXIT_OK


def _explain(specs: Sequence[Spec]) -> int:
    blocks = []
    for spec in specs:
        hints = "\n".join(f"    - {hint}" for hint in spec.on_failure)
        blocks.append(
            f"{spec.id}: {spec.title}\n"
            f"  Checks: {spec.checks}\n"
            f"  A pass means: {spec.pass_means}\n"
            f"  If it fails:\n{hints}"
        )
    print("\n\n".join(blocks))
    return EXIT_OK


def _run(args: argparse.Namespace, parser: argparse.ArgumentParser) -> int:
    from torch_suite import environment

    if args.test and (args.all or args.quick):
        parser.error("give test names, or --quick, or --all, but not both")
    specs = _select(args.test, args.all, parser)
    if args.workdir is not None and not args.workdir.is_dir():
        parser.error(f"--workdir: no such folder: {args.workdir}")

    # With '--json -' only JSON may reach stdout, so that a pipe into another program works.
    talk = sys.stderr if args.json == "-" else sys.stdout

    def say(text: str) -> None:
        print(text, file=talk, flush=True)

    started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    info = environment.describe()
    say(environment.one_line(info))
    gpus = len(info["gpus"])
    if args.device == "cuda" and gpus == 0:
        args.require_gpus = args.require_gpus or 1
    if args.require_gpus and gpus < args.require_gpus:
        say(f"This run needs {args.require_gpus} GPU, but PyTorch sees {gpus}.")
        say("Run 'torch-suite run install' to find out why.")
        results = []
        code = EXIT_NOT_CHECKED
    else:
        options = Options(
            device="cuda" if gpus and args.device != "cpu" else "cpu",
            gpus=gpus,
            nproc=args.nproc,
            timeout_s=args.timeout,
            stress_seconds=args.stress_seconds,
            workdir=args.workdir,
        )
        say(f"Running {len(specs)} test{'s' if len(specs) != 1 else ''}.\n")
        results = run_all(specs, options, on_result=lambda result: say(report.line(result)))
        code = exit_code(results)
        say("")
    say(report.summary(results, code))
    if args.json == "-":
        sys.stdout.write(report.as_json(results, info, code, started_at))
    elif args.json:
        Path(args.json).write_text(
            report.as_json(results, info, code, started_at), encoding="utf-8"
        )
    if args.report:
        Path(args.report).write_text(
            report.as_markdown(results, info, code, started_at), encoding="utf-8"
        )
    return code


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "list":
            return _list(args.json)
        if args.command == "explain":
            return _explain(_select(args.test, everything=True, parser=parser))
        return _run(args, parser)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return EXIT_INTERRUPTED
