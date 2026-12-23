"""Public entry points for preparing, inspecting and reconstructing a scene."""

import argparse
import json
from pathlib import Path

from PIL import Image

from .asset_manifest import BUNDLED_ASSETS
from .scan import Scan


def check_scan(path):
    scan = Scan(path)
    for i in range(scan.n):
        with Image.open(scan.photos / f"{i:04d}.jpg") as img:
            if img.size != (scan.width, scan.height):
                raise ValueError(f"Frame {i} has a different size from its depth map")
            img.load()
    if not scan.valid.any():
        raise ValueError("No usable depth samples")
    return dict(
        frames=scan.n,
        width=scan.width,
        height=scan.height,
        valid_fraction=float(scan.valid.mean()),
        scale="metres assumed",
    )


def _parser():
    parser = argparse.ArgumentParser(prog="vitascene", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prepare = sub.add_parser("prepare", help="Align video, COLMAP poses and depth in metres")
    prepare.add_argument("--input", type=Path, required=True, help="Capture directory")
    check = sub.add_parser("check", help="Validate a prepared scan offline")
    plan = sub.add_parser("plan", help="Plan views and compute structural evidence offline")
    compile_cmd = sub.add_parser(
        "compile", help="Compile a local scene JSON to full and cutaway GLBs and a plan"
    )
    compile_cmd.add_argument("scene", type=Path)
    build = sub.add_parser("build", help="Reconstruct and audit a scene using your API endpoint")
    build.add_argument("--base-url", help="HTTPS API base URL including any /v1 or gateway prefix")
    build.add_argument("--model", help="Model ID accepted by the service")
    build.add_argument(
        "--api-key-env", metavar="NAME", help="Name of the bearer token environment variable"
    )
    build.add_argument("--config", type=Path, help="Optional TOML defaults for the endpoint and limits")
    build.add_argument("--no-room-names", action="store_true", help="Skip the optional naming request")
    build.add_argument(
        "--send-images",
        action="store_true",
        required=True,
        help="Allow selected photos, geometry, asset summaries and previews to be sent to the endpoint",
    )
    for command in (prepare, plan, compile_cmd, build):
        command.add_argument("--output", type=Path, required=True, help="A new output directory")
    for command in (check, plan, build):
        command.add_argument("--scan", type=Path, required=True, help="Prepared scan directory")
    for command in (plan, build):
        command.add_argument(
            "--max-requests", type=int, default=34, help="Request cap including retries"
        )
    return parser


def _execute(args):
    if args.command == "prepare":
        from .colmap import prepare

        return prepare(args.input, args.output)
    if args.command == "compile":
        from .compiler import compile_room

        scene = json.loads(args.scene.read_bytes())
        args.output.mkdir(parents=True, exist_ok=False)
        report = compile_room(scene, BUNDLED_ASSETS, args.output, plan=True)
        return dict(components=report["components"], output=str(args.output))
    info = check_scan(args.scan)
    if args.command == "check":
        return info
    if args.max_requests < 1:
        raise ValueError("--max-requests must be positive")
    if args.output.resolve().is_relative_to(args.scan.resolve()):
        raise ValueError("Choose a directory outside the input scan")
    from .author import full_scene

    if args.command == "plan":
        return full_scene.plan(args.scan, args.output, request_cap=args.max_requests)
    from .author.client import configured

    return full_scene.run(
        args.scan,
        BUNDLED_ASSETS,
        args.output,
        configured(
            args.config,
            request_limit=args.max_requests,
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
        ),
        inventory=True,
        identity_review="repair",
        associate_views=True,
        refine_wall_faces=True,
        room_names=not args.no_room_names,
    )


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = _execute(args)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"vitascene: {exc}\n")
    print(json.dumps(result, ensure_ascii=False, allow_nan=False))
    if args.command == "build" and result.get("status") == "diagnostic":
        parser.exit(3, "Diagnostic draft only. Inspect summary.json before using any output.\n")
