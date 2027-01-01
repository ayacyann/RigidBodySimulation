"""Launch with system Python: python tests/test_bake_panel_e2e.py <Blender 5.2 executable>."""

import os
import re
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace


BACKENDS = ("BULLET_CPU", "XPBD_GPU")
CACHE_BUTTONS = ("rbs.bake_cache", "rbs.delete_bake")
KEY_BUTTONS = ("rbs.bake_to_frames", "rbs.delete_frames_bake")
CHAIN_DELETE = "rbs.delete_rigid_chain_frames"
CLEANUP = "rbs.cleanup_chain_location_keys"
COMBINED = "rbs.bake_cache_and_frames"
ESTIMATE = "rbs.estimate_bake"
FOLDOUT = "show_frames_bake_options"
OPTIONS = (
    ("frames_bake_scope",),
    ("frames_bake_step",),
    ("frames_bake_rotation_only", "frames_bake_new_action"),
)


class Layout:
    """Record widgets in display order and propagate parent availability."""

    def __init__(self, widgets=None, parent=None, row=None):
        self.widgets = [] if widgets is None else widgets
        self.parent = parent
        self.row_group = row
        self.enabled = self.active = True

    def _child(self, row=None):
        return Layout(self.widgets, self, row)

    def row(self, **kwargs):
        # Nested rows let each button set its own enabled state.
        return self._child(self.row_group or object())

    def column(self, **kwargs):
        return self._child()

    def box(self):
        return self._child()

    def _record(self, kind, name, text=""):
        available = True
        layout = self
        while layout is not None:
            available = available and layout.enabled and layout.active
            layout = layout.parent
        self.widgets.append((kind, name, text, self.row_group or object(), available))

    def prop(self, data, name, **kwargs):
        assert hasattr(data, name), name
        self._record("prop", name, kwargs.get("text", ""))

    def operator(self, name, **kwargs):
        # Validate registration independently of poll and layout availability.
        import bpy

        category, operator = name.split(".")
        getattr(getattr(bpy.ops, category), operator).get_rna_type()
        self._record("operator", name, kwargs.get("text", ""))
        return SimpleNamespace()

    def label(self, *, text="", **kwargs):
        self._record("label", "", text)

    def progress(self, *, text="", **kwargs):
        assert 0 <= kwargs["factor"] <= 1, kwargs
        self._record("progress", "", text)

    def separator(self, **kwargs):
        pass


def inspect_panel(panel, context, *, expanded, source, keys, errors, estimated=False):
    layout = Layout()
    panel.AYARBS_PT_bake.draw(SimpleNamespace(layout=layout), context)

    def check(condition, message):
        if not condition:
            errors.append(f"{context.scene.rbs_settings.solver_backend}, "
                          f"source={source}, keys={keys}, expanded={expanded}: {message}")

    rows = []
    previous = None
    for kind, name, _, row, _ in layout.widgets:
        if kind not in {"prop", "operator"}:
            continue
        if row is not previous:
            rows.append([])
        rows[-1].append(name)
        previous = row
    rows = tuple(map(tuple, rows))
    expected = (
        ("bake_frame_start", "bake_frame_end"),
        ("bake_preroll_frames", "rbs.sync_scene_frame_range"),
    )
    if keys:
        expected += (("rbs.bake_segment",) * 3,)
    expected += (("frames_delete_scope",), ("rbs.delete_segment_chain_frames",))
    expected += (CACHE_BUTTONS, (ESTIMATE,))
    expected += (KEY_BUTTONS, (CHAIN_DELETE,), (COMBINED,), (FOLDOUT,))
    if expanded:
        expected += OPTIONS + ((CLEANUP,),)
    check(rows == expected, f"control rows {rows!r}, expected {expected!r}")

    enabled = {name: state for kind, name, _, _, state in layout.widgets if kind == "operator"}
    check(enabled.get(CLEANUP) is ((not keys) if expanded else None), "wrong position cleanup state")
    for name, state in zip(
        (*CACHE_BUTTONS, ESTIMATE, *KEY_BUTTONS, CHAIN_DELETE, COMBINED),
        (not source and not keys, bool(source), not source and not keys,
         bool(source) and not keys, keys, True, not keys),
    ):
        check(enabled.get(name) is state, f"{name} availability {enabled.get(name)!r}, expected {state}")

    labels = [label for kind, _, label, _, _ in layout.widgets if kind == "label"]
    check(any(l.startswith(("分段烘焙", "Segment Bake")) for l in labels), "missing segment bake status")
    status = [label for label in labels if re.match(r"^(?:Bullet|XPBD) (?:cache:|缓存：)", label)]
    check(len(status) == 1, f"expected one cache status label, got {status!r}")
    if source and len(status) == 1:
        tag = "XPBD" if source == "XPBD_GPU" else "Bullet"
        check(status[0].startswith(tag + " "), f"cache label lost {tag} source: {status[0]!r}")
    estimates = [label for label in labels if label.startswith(("Est:", "预估："))]
    check(len(estimates) == int(estimated), f"estimate feedback {estimates!r}, expected={estimated}")
    for label in labels:
        if label in status:
            continue
        heading = re.fullmatch(
            r"Shared Bake Range|Bake (?:Frame )?Range|烘焙帧范围(?:（双后端共用）)?"
            r"|Bone Keyframe Bake|骨骼关键帧烘焙|删除范围|Delete Scope",
            label,
        )
        shot = label.startswith(("分段烘焙", "Segment Bake")) or (keys and label.startswith(("已写入 ", "Written ")))
        check(heading or label in estimates or shot, f"unexpected label {label!r}")

    progress = [label for kind, _, label, _, _ in layout.widgets if kind == "progress"]
    settings = context.scene.rbs_settings
    expected_progress = [settings.frames_bake_status] if settings.frames_bake_status else []
    check(progress == expected_progress, f"progress {progress!r}, expected {expected_progress!r}")
    return rows, enabled, status if source else []


def run_in_blender():
    import bpy

    assert bpy.app.background and bpy.app.version[:2] == (5, 2), bpy.app.version_string
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from test_gpu_bake_cache_e2e import _build_chain, bridge

    addon = bridge._load_addon()
    from RigidBodySimulation.modules import panel

    errors = []
    try:
        _, settings, _, _ = _build_chain()

        def compare(source=None, keys=False):
            for expanded in (False, True):
                settings.show_frames_bake_options = expanded
                snapshots = []
                for backend in BACKENDS:
                    settings.solver_backend = backend
                    snapshots.append(inspect_panel(
                        panel, bpy.context, expanded=expanded, source=source, keys=keys, errors=errors,
                    ))
                if snapshots[0] != snapshots[1]:
                    errors.append(f"CPU/GPU panel differs with source={source}, keys={keys}, expanded={expanded}")

        compare()
        for backend in BACKENDS:
            settings.solver_backend = backend
            assert bpy.ops.rbs.estimate_bake() == {"FINISHED"}, backend
            assert settings.bake_frame_seconds > 0, backend
            inspect_panel(panel, bpy.context, expanded=True, source=None, keys=False,
                          errors=errors, estimated=True)
            settings.bake_frame_seconds = 0
        for source in BACKENDS:
            settings.solver_backend = source
            assert bpy.ops.rbs.bake_cache() == {"FINISHED"}, source
            compare(source)
            # Write keys with the opposite backend selected.
            settings.solver_backend = next(backend for backend in BACKENDS if backend != source)
            assert bpy.ops.rbs.bake_to_frames() == {"FINISHED"}, source
            compare(source, keys=True)
            assert bpy.ops.rbs.delete_frames_bake() == {"FINISHED"}, source
            assert bpy.ops.rbs.delete_bake() == {"FINISHED"}, source
    finally:
        addon.unregister()
    assert not errors, "\n" + "\n".join(errors)
    print("BAKE_PANEL_E2E_OK", bpy.app.version_string)


def launch_blender(executable):
    with TemporaryDirectory(prefix="rbs-bake-panel-") as directory:
        env = dict(os.environ, BLENDER_USER_RESOURCES=directory, PYTHONDONTWRITEBYTECODE="1")
        for kind in ("CONFIG", "SCRIPTS", "DATAFILES", "EXTENSIONS"):
            env[f"BLENDER_USER_{kind}"] = str(Path(directory) / kind.lower())
        version = subprocess.check_output([executable, "--version"], env=env, text=True)
        if not re.search(r"^Blender 5\.2(?:\.|\s)", version, re.MULTILINE):
            raise SystemExit("This test requires Blender 5.2.")
        return subprocess.call([
            executable, "-b", "--factory-startup", "--python-exit-code", "1",
            "-P", str(Path(__file__).resolve()), "--", "--rbs-bake-panel-child",
        ], env=env)


if __name__ == "__main__":
    if "bpy" in sys.modules or "--rbs-bake-panel-child" in sys.argv:
        run_in_blender()
    elif len(sys.argv) == 2:
        raise SystemExit(launch_blender(sys.argv[1]))
    else:
        raise SystemExit(__doc__)
