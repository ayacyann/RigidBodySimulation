"""Run with system Python: python tests/test_release_install_e2e.py blender.exe <extension.zip>."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile


def _inside_blender():
    import addon_utils
    import bpy
    from bl_pkg import bl_extension_utils

    root = Path(os.environ["RBS_INSTALL_TEST_ROOT"]).resolve()
    archive = os.environ["RBS_TEST_ARCHIVE"]
    repo = next(r for r in bpy.context.preferences.extensions.repos if r.module == "user_default")
    for target in (repo.directory, bpy.utils.user_resource("SCRIPTS"), bpy.app.tempdir):
        if root not in Path(target).resolve().parents:
            raise RuntimeError(f"Refusing to install outside the temporary test profile: {target}")
    assert bpy.app.version[:2] == (5, 2)
    assert not bl_extension_utils.pkg_is_legacy_addon(archive)
    name = f"bl_ext.{repo.module}.rigid_body_simulation"
    result = bpy.ops.extensions.package_install_files(
        filepath=archive, repo=repo.module, enable_on_install=True,
    )
    assert result == {"FINISHED"}
    assert addon_utils.check(name)[1]
    assert root in Path(sys.modules[name].__file__).resolve().parents
    assert hasattr(bpy.context.scene, "rbs_settings") and bpy.ops.rbs.build_chain.get_rna_type()
    print("RBS_INSTALL_OK", bpy.app.version_string, name)


def _run(blender, archive):
    archive = Path(archive).resolve(strict=True)
    if not archive.name.endswith("-Blender5.2-extension.zip"):
        raise ValueError(f"Unrecognized package name: {archive.name}")
    with tempfile.TemporaryDirectory(prefix="rbs-test-") as root:
        env = dict(os.environ, BLENDER_USER_RESOURCES=root, RBS_INSTALL_TEST_ROOT=root,
                   RBS_TEST_ARCHIVE=str(archive))
        for key in ("CONFIG", "SCRIPTS", "EXTENSIONS", "DATAFILES"):
            path = Path(root) / key.lower()
            path.mkdir()
            env["BLENDER_USER_" + key] = str(path)
        env["TEMP"] = env["TMP"] = env["TMPDIR"] = root
        subprocess.run([blender, "-b", "--factory-startup", "--python-exit-code", "1",
                        "-P", str(Path(__file__).resolve())], cwd=root, env=env, check=True)


if __name__ == "__main__":
    if "RBS_INSTALL_TEST_ROOT" in os.environ:
        _inside_blender()
    elif len(sys.argv) >= 3:
        for arg in sys.argv[2:]:
            _run(sys.argv[1], arg)
    else:
        raise SystemExit(__doc__)
