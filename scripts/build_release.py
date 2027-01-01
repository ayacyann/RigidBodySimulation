"""Build the Rigid Body Simulation extension for Blender 5.2.x (Python 3.11+)."""

from __future__ import annotations

import argparse
import ast
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TARGET = "5.2"
MIN_VERSION = "5.2.0"
MAX_VERSION = "5.3.0"  # Exclusive in Blender extension manifests.


def _check_versions(files: dict[str, bytes]) -> str:
    manifest = tomllib.loads(files["blender_manifest.toml"].decode("utf-8"))
    bounds = manifest.get("blender_version_min"), manifest.get("blender_version_max")
    if bounds != (MIN_VERSION, MAX_VERSION):
        raise ValueError("Manifest must target Blender 5.2.x only")
    if manifest["id"] != "rigid_body_simulation" or manifest["type"] != "add-on":
        raise ValueError("Unexpected Blender extension identity")
    version = manifest["version"]
    for node in ast.parse(files["__init__.py"]).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "bl_info" for target in node.targets
        ):
            info = ast.literal_eval(node.value)
            if tuple(info["version"]) != tuple(map(int, version.split("."))):
                raise ValueError("Manifest and bl_info versions differ")
            if tuple(info["blender"]) != tuple(map(int, MIN_VERSION.split("."))):
                raise ValueError("bl_info must target Blender 5.2")
            return version
    raise ValueError("Missing bl_info in __init__.py")


def _collect_files() -> dict[str, bytes]:
    paths = [ROOT / name for name in ("__init__.py", "blender_manifest.toml", "LICENSE")]
    paths.extend(sorted((ROOT / "modules").glob("*.py")))
    # Stable bytes across Git checkouts with CRLF or LF working trees.
    return {p.relative_to(ROOT).as_posix(): p.read_bytes().replace(b"\r\n", b"\n") for p in paths}


def verify_archive(path: Path) -> None:
    """Reject stale, missing, duplicate, nested and non-runtime files."""
    expected = _collect_files()
    with zipfile.ZipFile(path) as archive:
        if sorted(archive.namelist()) != sorted(expected):
            raise ValueError("Archive entries differ from the extension file list")
        files = {name: archive.read(name) for name in expected}
    _check_versions(files)
    for name, source in files.items():
        if source != expected[name]:
            raise ValueError(f"Archive does not match source file {name}")
        if name.endswith(".py"):
            compile(source, name, "exec")


def build(targets: list[str], out_dir: Path, verify: bool = False) -> list[Path]:
    if targets != [TARGET]:
        raise ValueError("Only Blender 5.2 is supported")
    files = _collect_files()
    version = _check_versions(files)
    out_dir.mkdir(parents=True, exist_ok=True)
    output = out_dir / f"RigidBodySimulation-{version}-Blender{TARGET}-extension.zip"
    with zipfile.ZipFile(output, "w") as archive:
        for name, content in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 3
            entry.external_attr = 0o100644 << 16
            archive.writestr(entry, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
    if verify:
        verify_archive(output)
    return [output]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs=1, default=[TARGET], choices=[TARGET])
    parser.add_argument("--out-dir", type=Path, default=Path("dist"))
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    output, = build(args.targets, ROOT / args.out_dir, args.verify)
    print(f"{output} ({output.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
