"""Build target-specific Blender add-on and extension release archives."""

from __future__ import annotations

import argparse
import ast
import io
import re
try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10 and earlier
    tomllib = None
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _manifest_values(text: str) -> tuple[str, str]:
    """Return the manifest version and Blender minimum version."""
    if tomllib is None:
        version_match = re.search(r'^version\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
        blender_match = re.search(
            r'^blender_version_min\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE
        )
        if not version_match or not blender_match:
            raise ValueError("Could not parse manifest version fields")
        return version_match.group(1), blender_match.group(1)
    else:
        values = tomllib.loads(text)
        return values["version"], values["blender_version_min"]


def _bl_info_values(source: str) -> tuple[tuple[int, ...], tuple[int, ...]]:
    tree = ast.parse(source)
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
            isinstance(target, ast.Name) and target.id == "bl_info" for target in node.targets
        ):
            info = ast.literal_eval(node.value)
            return tuple(info["version"]), tuple(info["blender"])
    raise ValueError("__init__.py does not define bl_info")


def verify_archive(zip_path: Path | str, expected_version: str,
                   expected_blender_min: str, kind: str) -> None:
    """Validate a generated add-on or extension archive; raise ValueError on failure."""
    if kind not in ("addon", "extension"):
        raise ValueError("kind must be 'addon' or 'extension'")
    prefix = "RigidBodySimulation/" if kind == "addon" else ""
    required = (
        "__init__.py", "blender_manifest.toml", "LICENSE",
        "modules/__init__.py", "modules/core.py",
    )
    forbidden = ("__pycache__", ".pyc", "images/", "tests/", "scripts/", "dist/", ".git/")
    with zipfile.ZipFile(zip_path) as archive:
        names = archive.namelist()
        for name in names:
            normalized = name.replace("\\", "/")
            if any(token in normalized for token in forbidden):
                raise ValueError(f"Forbidden archive entry: {name}")
        for relative in required:
            if prefix + relative not in names:
                raise ValueError(f"Missing required archive entry: {prefix + relative}")
        init_source = archive.read(prefix + "__init__.py").decode("utf-8")
        version, blender = _bl_info_values(init_source)
        if version != tuple(int(part) for part in expected_version.split(".")):
            raise ValueError("Archive add-on version does not match expected version")
        expected_blender = tuple(int(part) for part in expected_blender_min.split("."))
        if blender != expected_blender:
            raise ValueError("Archive Blender version does not match expected minimum")
        manifest = archive.read(prefix + "blender_manifest.toml").decode("utf-8")
        manifest_version, manifest_blender = _manifest_values(manifest)
        if manifest_version != expected_version or manifest_blender != expected_blender_min:
            raise ValueError("Archive manifest version fields do not match expected values")
        core_source = archive.read(prefix + "modules/core.py").decode("utf-8")
        compile(core_source, prefix + "modules/core.py", "exec")


def _collect_files(target: tuple[int, int]) -> dict[str, bytes]:
    init_source = (ROOT / "__init__.py").read_text(encoding="utf-8")
    manifest_source = (ROOT / "blender_manifest.toml").read_text(encoding="utf-8")
    init_source, count = re.subn(
        r'("blender"\s*:\s*)\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\)',
        lambda match: f'{match.group(1)}({target[0]}, {target[1]}, 0)',
        init_source,
        count=1,
    )
    if count != 1:
        raise ValueError("Could not rewrite __init__.py Blender version")
    manifest_source, count = re.subn(
        r'(^blender_version_min\s*=\s*)["\'][^"\']+["\']',
        lambda match: f'{match.group(1)}"{target[0]}.{target[1]}.0"',
        manifest_source,
        count=1,
        flags=re.MULTILINE,
    )
    if count != 1:
        raise ValueError("Could not rewrite manifest Blender minimum")
    files = {
        "__init__.py": init_source.encode("utf-8"),
        "blender_manifest.toml": manifest_source.encode("utf-8"),
        "LICENSE": (ROOT / "LICENSE").read_bytes(),
    }
    for path in sorted((ROOT / "modules").glob("*.py")):
        if path.name in ("__pycache__",) or path.suffix in (".pyc", ".pyo"):
            continue
        files[f"modules/{path.name}"] = path.read_bytes()
    return files


def build(targets: list[str], out_dir: Path, verify: bool = False) -> list[Path]:
    manifest = (ROOT / "blender_manifest.toml").read_text(encoding="utf-8")
    version, _ = _manifest_values(manifest)
    init_version, _ = _bl_info_values((ROOT / "__init__.py").read_text(encoding="utf-8"))
    if init_version != tuple(int(part) for part in version.split(".")):
        raise ValueError("Manifest version does not match __init__.py bl_info version")
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for target_text in targets:
        match = re.fullmatch(r"(\d+)\.(\d+)", target_text)
        if not match:
            raise ValueError(f"Invalid Blender target {target_text!r}; expected M.m")
        major, minor = map(int, match.groups())
        blender_min = f"{major}.{minor}.0"
        files = _collect_files((major, minor))
        for kind, addon in (("addon", True), ("extension", False)):
            filename = f"RigidBodySimulation-{version}-Blender{major}.{minor}-{kind}.zip"
            output = out_dir / filename
            with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED) as archive:
                for relative, data in sorted(files.items()):
                    archive.writestr(
                        f"RigidBodySimulation/{relative}" if addon else relative, data
                    )
            if verify:
                verify_archive(output, version, blender_min, kind)
            outputs.append(output)
    return outputs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", nargs="+", default=["4.2", "5.2"], metavar="M.m")
    parser.add_argument("--out-dir", default="dist")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    outputs = build(args.targets, out_dir, args.verify)
    print(f"{'Archive':<64} {'Bytes':>10}")
    for output in outputs:
        print(f"{output.name:<64} {output.stat().st_size:>10}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
