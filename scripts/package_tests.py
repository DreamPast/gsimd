#!/usr/bin/env python3
"""Build Rust test binaries for copy-to-target testing.

Examples:
  python scripts/package_tests.py
  python scripts/package_tests.py --targets aarch64-unknown-linux-gnu --profile release
  python scripts/package_tests.py --targets x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu --clean
  python scripts/package_tests.py --repeats 100
  python scripts/package_tests.py --targets aarch64-unknown-linux-gnu -- --test numeric

The script runs `cargo test --no-run` for each target, copies the generated
test executables into `target/test-bundles/<target>/bin/`, and writes
`manifest.json`, `run-all.sh`, and `run-all.ps1` next to them.
"""

import argparse
import json
import os
import shutil
import stat
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path


def host_triple() -> str:
    result = subprocess.run(
        ["rustc", "-vV"],
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    for line in result.stdout.splitlines():
        if line.startswith("host:"):
            return line.split(":", 1)[1].strip()
    raise RuntimeError("unable to detect host target from rustc -vV")


def executable_display_name(path: Path) -> str:
    return path.stem if path.suffix == ".exe" else path.name


def parse_repeats(value: str) -> int:
    repeats = int(value)
    if repeats < 0:
        raise argparse.ArgumentTypeError("--repeats must be greater than or equal to 0")
    return repeats


def write_text(path: Path, text: str, newline: str | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline=newline) as file:
        file.write(text)


def cargo_test_no_run(
    repo_root: Path,
    target: str,
    profile: str,
    features: list[str],
    all_features: bool,
    no_default_features: bool,
    cargo_args: list[str],
) -> list[dict]:
    args = ["cargo", "test", "--no-run", "--message-format=json", "--target", target]
    if profile == "release":
        args.append("--release")
    if all_features:
        args.append("--all-features")
    if no_default_features:
        args.append("--no-default-features")
    if features:
        args.extend(["--features", ",".join(features)])
    args.extend(cargo_args)

    process = subprocess.Popen(
        args,
        cwd=repo_root,
        env=os.environ.copy(),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    artifacts: list[dict] = []
    assert process.stdout is not None
    for line in process.stdout:
        stripped = line.strip()
        if stripped.startswith("{"):
            try:
                message = json.loads(stripped)
            except json.JSONDecodeError:
                print(line, end="")
                continue

            if (
                message.get("reason") == "compiler-artifact"
                and message.get("executable") is not None
                and message.get("profile", {}).get("test") is True
            ):
                artifacts.append(message)
            continue

        print(line, end="")

    return_code = process.wait()
    if return_code != 0:
        raise RuntimeError(f"cargo test --no-run failed for {target}")

    return artifacts


def write_runners(bundle_dir: Path, repeats: int | None) -> None:
    default_repeats = "" if repeats is None else str(repeats)
    run_sh = f"""#!/usr/bin/env sh
set -eu

DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)"
status=0
default_repeats="{default_repeats}"
repeats="$default_repeats"

while [ "$#" -gt 0 ]; do
    case "$1" in
        --repeats)
            [ "$#" -ge 2 ] || {{ echo "error: --repeats requires a value" >&2; exit 2; }}
            repeats="$2"
            shift 2
            ;;
        --repeats=*)
            repeats="${{1#*=}}"
            shift
            ;;
        --)
            shift
            break
            ;;
        *)
            break
            ;;
    esac
done

if [ -n "$repeats" ]; then
    export REPEATS="$repeats"
fi

for test_bin in "$DIR"/bin/*; do
    [ -f "$test_bin" ] || continue
    [ -x "$test_bin" ] || chmod +x "$test_bin" 2>/dev/null || true
    echo "==> $(basename "$test_bin")"
    "$test_bin" "$@" || status=$?
done

exit "$status"
"""
    run_sh_path = bundle_dir / "run-all.sh"
    write_text(run_sh_path, run_sh, newline="\n")
    run_sh_path.chmod(run_sh_path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)

    ps_default_repeats = "" if repeats is None else str(repeats)
    run_ps1 = f"""param(
    [string]$Repeats = "{ps_default_repeats}"
)

$ErrorActionPreference = "Continue"
$status = 0
$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$testArgs = $args

if ($Repeats -ne "") {{
    $env:REPEATS = $Repeats
}}

Get-ChildItem -LiteralPath (Join-Path $dir "bin") -File | ForEach-Object {{
    Write-Host "==> $($_.Name)"
    & $_.FullName @testArgs
    if ($LASTEXITCODE -ne 0) {{
        $status = $LASTEXITCODE
    }}
}}

exit $status
"""
    write_text(bundle_dir / "run-all.ps1", run_ps1, newline="\n")


def package_target(
    repo_root: Path,
    bundle_root: Path,
    target: str,
    profile: str,
    features: list[str],
    all_features: bool,
    no_default_features: bool,
    cargo_args: list[str],
    repeats: int | None,
) -> dict:
    print(f"==> Building tests for {target}")
    artifacts = cargo_test_no_run(
        repo_root,
        target,
        profile,
        features,
        all_features,
        no_default_features,
        cargo_args,
    )

    bundle_dir = bundle_root / target
    bin_dir = bundle_dir / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)

    tests = []
    for artifact in artifacts:
        source = Path(artifact["executable"])
        if not source.exists():
            raise RuntimeError(f"Cargo reported a test executable that does not exist: {source}")

        destination = bin_dir / source.name
        shutil.copy2(source, destination)
        print(f"    copied {executable_display_name(source)}")

        tests.append(
            {
                "name": artifact.get("target", {}).get("name"),
                "file": f"bin/{source.name}",
                "source": str(source),
            }
        )

    manifest = {
        "package": "gsimd",
        "target": target,
        "profile": profile,
        "repeats": repeats,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "tests": tests,
    }
    write_text(bundle_dir / "manifest.json", json.dumps(manifest, indent=2) + "\n", newline="\n")
    write_runners(bundle_dir, repeats)

    return {"target": target, "tests": len(tests), "directory": str(bundle_dir)}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Cross-compile Rust test binaries and collect them into copyable bundles."
    )
    parser.add_argument("--targets", nargs="*", default=[], help="Rust target triples to build.")
    parser.add_argument("--out-dir", default="target/test-bundles", help="Bundle output directory.")
    parser.add_argument("--profile", choices=["debug", "release"], default="debug")
    parser.add_argument("--features", nargs="*", default=[], help="Cargo features to enable.")
    parser.add_argument("--all-features", action="store_true")
    parser.add_argument("--no-default-features", action="store_true")
    parser.add_argument("--clean", action="store_true", help="Remove the bundle output directory first.")
    parser.add_argument(
        "--repeats",
        type=parse_repeats,
        default=None,
        help="Default REPEATS value used by generated run-all scripts.",
    )
    parser.add_argument(
        "cargo_args",
        nargs=argparse.REMAINDER,
        help="Extra cargo arguments after '--', for example: -- --test numeric",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[1]
    bundle_root = (repo_root / args.out_dir).resolve()
    targets = args.targets or [host_triple()]
    cargo_args = args.cargo_args[1:] if args.cargo_args[:1] == ["--"] else args.cargo_args

    if args.clean and bundle_root.exists():
        shutil.rmtree(bundle_root)
    bundle_root.mkdir(parents=True, exist_ok=True)

    summaries = [
        package_target(
            repo_root,
            bundle_root,
            target,
            args.profile,
            args.features,
            args.all_features,
            args.no_default_features,
            cargo_args,
            args.repeats,
        )
        for target in targets
    ]

    print("\nPackaged test bundles:")
    for summary in summaries:
        print(f"  {summary['target']}: {summary['tests']} tests -> {summary['directory']}")

    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(1)
