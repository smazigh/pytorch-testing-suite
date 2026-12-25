"""The ``torch-suite`` command."""

from __future__ import annotations

import argparse
import json
import os
import signal
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from torch_suite import __version__, cluster, environment, report
from torch_suite.catalog import BY_ID, SPECS, Spec
from torch_suite.runner import (
    EXIT_INTERRUPTED,
    EXIT_NOT_CHECKED,
    EXIT_OK,
    Options,
    Result,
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


def _seconds(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        value = 0
    if not 0 < value < float("inf"):
        raise argparse.ArgumentTypeError(f"must be a number of seconds above 0, not {text!r}")
    return value


def _count(text: str) -> int:
    if not text.isdecimal() or int(text) < 1:
        raise argparse.ArgumentTypeError(f"must be a whole number above 0, not {text!r}")
    return int(text)


def _new_file(text: str) -> str:
    """Refuse a target that cannot be written now, not after minutes of testing."""
    if text != "-" and (not Path(text).parent.is_dir() or Path(text).is_dir()):
        raise argparse.ArgumentTypeError(f"cannot write to {text!r}: no such folder")
    return text


def _folder(text: str) -> Path:
    if not Path(text).is_dir():
        raise argparse.ArgumentTypeError(f"no such folder: {text!r}")
    return Path(text)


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
    run.add_argument(
        "--json", type=_new_file, metavar="FILE", help="write the results as JSON ('-': stdout)"
    )
    run.add_argument(
        "--report", type=_new_file, metavar="FILE", help="write a readable report as Markdown"
    )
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
        "--timeout",
        type=_seconds,
        metavar="S",
        help="seconds before a test counts as hanging (default: 300)",
    )
    run.add_argument(
        "--stress-seconds",
        type=_seconds,
        default=20.0,
        metavar="S",
        help="how long 'stress' runs (default: 20)",
    )
    run.add_argument(
        "--workdir",
        type=_folder,
        metavar="DIR",
        help="folder for temporary files; on several machines one that all of them share",
    )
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
    if args.test and (args.all or args.quick):
        parser.error("give test names, or --quick, or --all, but not both")
    specs = _select(args.test, args.all, parser)
    place = cluster.find_place(os.environ)
    if place is not None and args.nproc is not None:
        parser.error("--nproc: torchrun sets the number of processes, with --nproc-per-node")

    # With '--json -' only JSON may reach stdout, so that a pipe into another program works.
    # Under torchrun only rank 0 speaks, otherwise every line would appear many times.
    talk = sys.stderr if args.json == "-" else sys.stdout
    leader = place is None or place.rank == 0

    def say(text: str) -> None:
        if leader:
            print(text, file=talk, flush=True)

    started_at = datetime.now(UTC).isoformat(timespec="seconds")
    info = environment.describe()
    if info["torch"] is None:
        # Without PyTorch this process cannot reach the others, so it speaks for itself.
        leader = True
        say(f"PyTorch cannot be imported: {info['torch_error']}")
        say("Only 'install' runs until that is fixed.")
        specs, place = [BY_ID["install"]], None
    team = cluster.Team.join(place) if place is not None else None
    # The number of GPUs that every machine has at least.
    gpus = len(info["gpus"])
    if team is not None and place is not None:
        machines = cluster.gpus_of_each_machine(team, gpus)
        gpus = min(machines)
        info["machines"], info["processes"] = len(machines), place.world_size
    say(environment.one_line(info))

    wanted = args.require_gpus or (1 if args.device == "cuda" else 0)
    if place is not None and args.device == "cuda":
        wanted = max(wanted, place.local_world_size)
    if gpus < wanted:
        on = "every machine needs" if info.get("machines", 1) > 1 else "this run needs"
        say(f"{on.capitalize()} {wanted} GPU{'s' if wanted > 1 else ''}, but PyTorch sees {gpus}.")
        say("Run 'torch-suite run install' to find out why.")
        results = []
        code = EXIT_NOT_CHECKED
    else:
        enough = gpus >= (place.local_world_size if place is not None else 1)
        options = Options(
            device="cuda" if enough and args.device != "cpu" else "cpu",
            gpus=gpus,
            nproc=args.nproc,
            timeout_s=args.timeout,
            stress_seconds=args.stress_seconds,
            workdir=args.workdir,
        )
        if gpus and options.device == "cpu" and args.device == "auto":
            say("Fewer GPUs than processes on a machine, so everything runs on the CPU.")
        say(f"Running {len(specs)} test{'s' if len(specs) != 1 else ''}.\n")

        def show(result: Result) -> None:
            say(report.line(result))

        if team is not None:
            results = cluster.run_all(team, specs, options, on_result=show)
        else:
            results = run_all(specs, options, on_result=show)
        code = exit_code(results)
        say("")
    say(report.summary(results, code))
    if leader:
        _write(args, results, info, code, started_at)
    return code


def _write(
    args: argparse.Namespace,
    results: Sequence[Result],
    info: dict[str, Any],
    code: int,
    started_at: str,
) -> None:
    if args.json == "-":
        sys.stdout.write(report.as_json(results, info, code, started_at))
    elif args.json:
        text = report.as_json(results, info, code, started_at)
        Path(args.json).write_text(text, encoding="utf-8")
    if args.report:
        text = report.as_markdown(results, info, code, started_at)
        Path(args.report).write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "list":
        return _list(args.json)
    if args.command == "explain":
        return _explain(_select(args.test, everything=True, parser=parser))
    # Slurm and Kubernetes end a job with SIGTERM. Leave in order, so that no worker stays behind.
    before = signal.signal(signal.SIGTERM, lambda number, frame: sys.exit(128 + number))
    try:
        return _run(args, parser)
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return EXIT_INTERRUPTED
    finally:
        signal.signal(signal.SIGTERM, before)
