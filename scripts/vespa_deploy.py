#!/usr/bin/env python3
"""Deploy the optional Vespa application (ADR-0014).

    uv run python scripts/heavy_lock.py -- uv run python scripts/vespa_deploy.py deploy \\
        --layout 16,8,8,8,8 [--layout 768,768,768,80,0 ...] [--model PATH/m_<12 hex>.json ...]

A layout is ``text_emb,video_emb_wrist,video_emb_third_person,motion_sensor_emb_canonical,
motion_sensor_emb_robot`` (0 = the field is absent). A model file is an exported LightGBM JSON
named by its native model key. The deployed layouts and models are kept (union); an unchanged
application is not sent again. ``--allow-schema-removal`` permits dropping schemas this tool does
not know, with their documents.

The endpoints come from ``ROBOSEARCH_VESPA_CONFIG_URL`` / ``ROBOSEARCH_VESPA_URL`` (loopback by
default) and are never printed. Exit codes: 0 deployed and serving, 1 failed or the server asks
for a restart / re-feed, 2 usage error.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from collections.abc import Sequence
from pathlib import Path

from robosearch.index._vespa.deploy import deploy_application
from robosearch.index._vespa.layout import VectorLayout
from robosearch.schemas import IndexUnavailableError
from robosearch.settings import get_settings


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="vespa_deploy.py", description="Deploy the RoboSearch Vespa application."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    deploy = commands.add_parser("deploy", help="deploy layouts and models, wait until serving")
    deploy.add_argument(
        "--layout",
        action="append",
        required=True,
        metavar="T,W,P,C,R",
        help="vector dims of a segment schema (repeatable)",
    )
    deploy.add_argument(
        "--model",
        action="append",
        default=[],
        metavar="PATH",
        help="exported LightGBM JSON named m_<12 hex>.json (repeatable)",
    )
    deploy.add_argument("--allow-schema-removal", action="store_true")
    deploy.add_argument("--timeout", type=float, default=300.0, help="seconds to become ready")
    return parser


def _read_models(paths: Sequence[str]) -> dict[str, bytes]:
    models: dict[str, bytes] = {}
    for raw in paths:
        path = Path(raw)
        if path.suffix != ".json" or not path.stem.startswith("m_"):
            raise ValueError(f"a model file must be named m_<12 hex>.json, got {path.name!r}")
        data = path.read_bytes()
        if models.get(path.stem, data) != data:
            raise ValueError(f"two different files for the model key {path.stem}")
        models[path.stem] = data
    return models


def main(argv: Sequence[str] | None = None) -> int:
    try:
        args = _parser().parse_args(argv)
    except SystemExit as exc:  # argparse already wrote the message
        return int(exc.code or 0)
    try:
        layouts = [VectorLayout.parse(s) for s in args.layout]
        models = _read_models(args.model)
        settings = get_settings()
        report = deploy_application(
            layouts,
            models,
            config_url=settings.vespa_config_url,
            query_url=settings.vespa_url,
            allow_schema_removal=args.allow_schema_removal,
            timeout_sec=args.timeout,
        )
    except (ValueError, OSError, IndexUnavailableError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    summary = dataclasses.asdict(report)
    summary["wait_sec"] = round(report.wait_sec, 1)
    print(json.dumps(summary, indent=2))
    blocking = [a for a in report.pending_actions if a.startswith(("restart", "refeed"))]
    if blocking:
        print(
            "error: the server needs further action before the change is in effect "
            "(see pending_actions)",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
