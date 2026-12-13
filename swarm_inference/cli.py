"""Command-line entry point: ``python3 -m swarm_inference.cli <subcommand>``.

Subcommands ``voter``, ``provider`` and ``gateway`` start long-running
processes and forward their remaining arguments to the module ``main``.
``client`` runs one scripted session against a gateway or local provider.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from . import gateway as gateway_mod
from . import journal as journal_mod
from . import provider as provider_mod
from .client import InferenceClient

__all__ = ["main"]


def _client_command(args: argparse.Namespace) -> int:
    client = InferenceClient(args.endpoint, token=args.token, cursor_store_path=args.cursor)
    if args.action == "health":
        out = client.health()
    elif args.action == "models":
        out = client.list_models()
    elif args.action == "start":
        result = client.start_session(
            args.model, args.prompt, max_tokens=args.max_tokens,
            disconnect_policy=args.policy, tool_at_pos=args.tool_at,
            stop_after_tokens=args.stop_after,
        )
        out = {"session_id": result.session_id, "tokens": result.text(),
               "reason": result.reason, "closed_early": result.closed_early}
    elif args.action == "resume":
        result = client.resume_session(args.session_id, last_acked_pos=args.last_acked)
        out = {"session_id": result.session_id, "tokens": result.text(),
               "reason": result.reason, "replaced_acked": result.replaced_acked,
               "duplicates_seen": result.duplicates_seen,
               "resume_time_ms": result.resume_time_ms}
    else:  # control
        out = client.control_session(args.session_id, args.control_action)
    print(json.dumps(out, sort_keys=True, indent=2))
    return 0


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="swarm_inference.cli")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("voter", help="run a journal voter (forwards args)", add_help=False)
    sub.add_parser("provider", help="run a provider node (forwards args)", add_help=False)
    sub.add_parser("gateway", help="run a gateway (forwards args)", add_help=False)

    client = sub.add_parser("client", help="one-shot client operations")
    client.add_argument("--endpoint", required=True)
    client.add_argument("--token")
    client.add_argument("--cursor")
    actions = client.add_subparsers(dest="action", required=True)
    actions.add_parser("health")
    actions.add_parser("models")
    start = actions.add_parser("start")
    start.add_argument("--model", required=True)
    start.add_argument("--prompt", default="")
    start.add_argument("--max-tokens", type=int, default=16)
    start.add_argument("--policy", default="continue", choices=["continue", "cancel", "pause"])
    start.add_argument("--tool-at", type=int)
    start.add_argument("--stop-after", type=int)
    resume = actions.add_parser("resume")
    resume.add_argument("--session-id", required=True)
    resume.add_argument("--last-acked", type=int)
    control = actions.add_parser("control")
    control.add_argument("--session-id", required=True)
    control.add_argument("--control-action", required=True, choices=["cancel", "pause"])
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch to a subcommand. Returns the process exit code."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] == "voter":
        return journal_mod.main(raw[1:])
    if raw and raw[0] == "provider":
        return provider_mod.main(raw[1:])
    if raw and raw[0] == "gateway":
        return gateway_mod.main(raw[1:])
    args = _build_parser().parse_args(raw)
    return _client_command(args)


if __name__ == "__main__":
    sys.exit(main())
