"""Minimal operator CLI for inspecting and stopping Stitch runs."""

import argparse
import json
import sys

import modal

from stitch.client import StitchClient, StitchError
from stitch.run import stop_run


def _fetch_status_via_modal(run_id: str, environment: str | None) -> dict:
    control = modal.Cls.from_name(
        f"stitch-{run_id}", "Control", environment_name=environment
    )()
    return control.status.remote()


def format_status(run_id: str, status: dict) -> str:
    """Formats a Control `/status` payload as a concise operator summary."""
    mode = status.get("mode") or status.get("adapters_mode") or "weights"
    serving = status.get("serving") or {}
    serving_total = sum(serving.values())
    serving_detail = ", ".join(f"v{v}:{n}" for v, n in sorted(serving.items()))
    gpus = status.get("gpus") or {}
    gpu_summary = (
        ", ".join(f"{name} x{count}" for name, count in sorted(gpus.items())) or "none"
    )
    lines = [
        f"run: {run_id}",
        f"mode: {mode}  head: {status.get('head')}  adapters_seq: {status.get('adapters_seq', 0)}",
        f"serving: {serving_total}"
        + (f" ({serving_detail})" if serving_detail else "")
        + f"  catching_up: {status.get('catching_up', 0)}",
        f"gpus: {gpu_summary}",
    ]
    engines = status.get("engines") or []
    if engines:
        lines.append("engines:")
        for eng in engines:
            lines.append(
                f"  {eng['id']}  {eng['state']}  gpu={eng.get('gpu') or '-'}"
                f"  v={eng.get('version')}  seq={eng.get('adapters_seq', 0)}"
                f"  busy={'yes' if eng.get('busy') else 'no'}"
            )
    return "\n".join(lines)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="stitch", description="Stitch operator CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_status = sub.add_parser("status", help="Show a run's control status and engines")
    p_status.add_argument("run_id", help="Run ID (without 'stitch-' prefix)")
    p_status.add_argument(
        "--control-url", help="Control API base URL (skips Modal lookup)"
    )
    p_status.add_argument("--env", default=None, help="Modal environment name")
    p_status.add_argument("--json", action="store_true", help="Print raw JSON status")

    p_stop = sub.add_parser("stop", help="Stop a run's Modal app")
    p_stop.add_argument("run_id", help="Run ID (without 'stitch-' prefix)")
    p_stop.add_argument(
        "--keep-state",
        action="store_true",
        help="Keep the run's entry in stitch-control-state",
    )
    p_stop.add_argument("--env", default=None, help="Modal environment name")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    try:
        if args.command == "status":
            if args.control_url:
                data = StitchClient(args.control_url).status()
            else:
                data = _fetch_status_via_modal(args.run_id, args.env)
            if args.json:
                print(json.dumps(data, indent=2, sort_keys=True))
            else:
                print(format_status(args.run_id, data))
            return 0
        if args.command == "stop":
            stop_run(
                args.run_id,
                clear_state=not args.keep_state,
                environment=args.env,
            )
            suffix = " (kept state)" if args.keep_state else ""
            print(f"stopped stitch-{args.run_id}{suffix}")
            return 0
    except (StitchError, modal.exception.NotFoundError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
