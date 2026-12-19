"""Texture-priority material flattening & non-destructive Cycles albedo baking
for the Blender -> Unity / Tuanjie GPU Bridge.

Blender shader graphs (procedural Emission/Noise/AO, Toon, mmd_shader, custom
node groups) are incompatible with Unity/Tuanjie FBX & glTF importers, which
only read ``Image Texture`` nodes directly connected to ``Principled BSDF``.

This module provides:
  * Pure-Python texture discovery, name normalization & manifest builders
    (testable without ``bpy``).
  * Recursive shader node-tree image extraction (enters ``ShaderNodeGroup``,
    recognizes ``Emission``/``Diffuse``/``Toon``/``Principled`` & Chinese/English
    socket names).
  * Non-destructive Cycles albedo baking (``AUTO`` / ``EMIT`` / ``DIFFUSE`` /
    ``COMBINED``, saving raw sRGB PNG via ``img.save()`` without AgX/Filmic
    tone-map distortion).
  * ``MaterialExportContext``: temporarily swaps exported meshes onto clean
    white-tinted ``Image Texture -> Principled BSDF`` materials during
    FBX/glTF export and restores every original slot/material/polygon index on
    exit so the user's ``.blend`` file stays completely untouched.
  * ``convert_rig_materials_in_scene``: explicit in-scene conversion helper
    backing the one-click Undo-able operator in ``AYARBS_PT_unity_bridge``.
"""

from __future__ import annotations

import os
import re
import shutil
from contextlib import AbstractContextManager

IMAGE_EXTENSIONS = (
    ".png",
    ".tga",
    ".webp",
    ".jpg",
    ".jpeg",
    ".tif",
    ".tiff",
    ".bmp",
    ".exr",
)
_EXT_RANK = {ext: idx for idx, ext in enumerate(IMAGE_EXTENSIONS)}

MATERIAL_MODES = (
    "TEXTURE_OR_BAKE",
    "FORCE_BAKE",
    "TEXTURE_PRIORITY",
    "KEEP_ORIGINAL",
)
BAKE_TYPES = ("AUTO", "EMIT", "DIFFUSE", "COMBINED")

_BLENDER_DUP_SUFFIX_RE = re.compile(r"\.\d{3,}$")
_MAT_PREFIX_RE = re.compile(r"^(?:mat|mi|m)[_\-\s]+", re.IGNORECASE)
_ALBEDO_SUFFIXES = ("_albedo", "_basecolor", "_base_color", "_diffuse", "_color", "_col", "_tex", "_d")


# ---------------------------------------------------------------------------
# Pure-Python helpers (no bpy dependency)
# ---------------------------------------------------------------------------

def sanitize_filename(name: str, fallback: str = "material") -> str:
    """Make a Blender object/material name safe as a cross-platform filename stem."""
    text = str(name or "").strip()
    for ch in '<>:"/\\|?*':
        text = text.replace(ch, "_")
    text = text.rstrip(" .")
    return text or fallback


def strip_material_prefix(name: str) -> str:
    """Strip Blender numeric duplicate suffixes (``.001``) and ``MAT_``/``M_`` prefixes."""
    text = str(name or "").strip()
    text = _BLENDER_DUP_SUFFIX_RE.sub("", text)
    stripped = _MAT_PREFIX_RE.sub("", text)
    return stripped.strip() or text


def build_texture_search_dirs(out_dir: str, blend_dir: str = "", explicit_dir: str = "") -> list[str]:
    """Return prioritized, deduplicated existing texture search directories.

    Priority:
      1. User-specified ``explicit_dir`` (if provided)
      2. Export target ``<out_dir>/Textures`` & ``<out_dir>/Texture``
         (so curated Unity/Tuanjie textures win over older ``.blend`` siblings)
      3. ``.blend`` sibling ``Textures/``, ``Texture/``, ``tex/``, ``maps/``, ``Images/``, ``.``
      4. ``out_dir`` itself
    """
    candidates = []
    if explicit_dir:
        candidates.append(explicit_dir)
    if out_dir:
        candidates.append(os.path.join(out_dir, "Textures"))
        candidates.append(os.path.join(out_dir, "Texture"))
    if blend_dir:
        for sub in ("Textures", "Texture", "textures", "texture", "tex", "maps", "Images"):
            candidates.append(os.path.join(blend_dir, sub))
        candidates.append(blend_dir)
    if out_dir:
        candidates.append(out_dir)

    seen = set()
    result = []
    for path in candidates:
        if not path:
            continue
        abs_p = os.path.abspath(path)
        key = os.path.normcase(abs_p)
        if key in seen:
            continue
        seen.add(key)
        if os.path.isdir(abs_p):
            result.append(abs_p)
    return result


def index_texture_files(search_dirs: list[str]) -> dict[str, str]:
    """Index image files across ``search_dirs`` keyed by lowercase filename stem.

    Earlier directories win over later directories; within the same directory,
    lossless extensions (``.png``, ``.tga``) win over lossy ones (``.jpg``).
    """
    index: dict[str, str] = {}
    for d in search_dirs:
        try:
            entries = os.listdir(d)
        except OSError:
            continue
        local_best: dict[str, tuple[int, str]] = {}
        for fn in entries:
            full = os.path.join(d, fn)
            if not os.path.isfile(full):
                continue
            stem, ext = os.path.splitext(fn)
            ext_l = ext.lower()
            if ext_l not in _EXT_RANK:
                continue
            rank = _EXT_RANK[ext_l]
            key = stem.strip().lower()
            prev = local_best.get(key)
            if prev is None or rank < prev[0]:
                local_best[key] = (rank, full)
        for key, (_rank, full) in local_best.items():
            if key not in index:
                index[key] = full
    return index


def match_texture_for_name(name: str, tex_index: dict[str, str], allow_prefix_strip: bool = True) -> str:
    """Resolve an image path matching ``name`` (exact, sanitized, stripped prefix, or albedo suffix)."""
    if not name or not tex_index:
        return ""
    raw = str(name).strip()
    no_dup = _BLENDER_DUP_SUFFIX_RE.sub("", raw)
    candidates = [raw, no_dup, sanitize_filename(raw), sanitize_filename(no_dup)]
    if allow_prefix_strip:
        sp = strip_material_prefix(raw)
        candidates.append(sp)
        candidates.append(sanitize_filename(sp))

    seen = set()
    ordered = []
    for c in candidates:
        k = c.strip().lower()
        if k and k not in seen:
            seen.add(k)
            ordered.append(k)

    for k in ordered:
        hit = tex_index.get(k)
        if hit:
            return hit
    for k in ordered:
        for suf in _ALBEDO_SUFFIXES:
            hit = tex_index.get(k + suf)
            if hit:
                return hit
    return ""


def classify_socket_role(socket_name: str, node_type: str = "") -> str:
    """Map an English or Chinese Blender shader socket name to a PBR channel role."""
    s = str(socket_name or "").strip().lower()
    nt = str(node_type or "").upper()
    if nt in {"NORMAL_MAP", "BUMP"}:
        return "normal"
    if any(k in s for k in ("normal", "法向", "bump", "凹凸")):
        return "normal"
    if any(k in s for k in ("rough", "糙度", "粗糙")):
        return "roughness"
    if any(k in s for k in ("metal", "金属")):
        return "metallic"
    if s == "alpha" or "opacity" in s or "透明" in s:
        return "alpha"
    if nt == "BSDF_PRINCIPLED" and ("emission" in s or "自发光" in s):
        return "emission"
    if any(k in s for k in ("base color", "base_color", "基础色", "albedo", "diffuse", "漫射", "color", "颜色", "base tex", "texture")):
        return "base_color"
    return ""


def make_material_manifest_entry(
    mesh_name: str,
    material_name: str,
    slot_index: int = 0,
    base_color_tex: str = "",
    normal_tex: str = "",
    roughness_tex: str = "",
    metallic_tex: str = "",
    emission_tex: str = "",
    alpha_tex: str = "",
    base_color_factor=(1.0, 1.0, 1.0, 1.0),
    roughness_factor: float = 0.85,
    metallic_factor: float = 0.0,
    alpha_mode: str = "OPAQUE",
    source: str = "FALLBACK_COLOR",
) -> dict:
    """Build a JSON-serializable material entry for the optional ``.rbsb`` ``materials[]`` list."""
    c = list(base_color_factor) if base_color_factor is not None else [1.0, 1.0, 1.0, 1.0]
    while len(c) < 4:
        c.append(1.0)
    return {
        "meshName": str(mesh_name),
        "materialName": str(material_name),
        "slotIndex": int(slot_index),
        "baseColorTexture": str(base_color_tex or "").replace("\\", "/"),
        "normalTexture": str(normal_tex or "").replace("\\", "/"),
        "roughnessTexture": str(roughness_tex or "").replace("\\", "/"),
        "metallicTexture": str(metallic_tex or "").replace("\\", "/"),
        "emissionTexture": str(emission_tex or "").replace("\\", "/"),
        "alphaTexture": str(alpha_tex or "").replace("\\", "/"),
        "baseColorFactor": [round(float(x), 5) for x in c[:4]],
        "roughnessFactor": round(float(roughness_factor), 4),
        "metallicFactor": round(float(metallic_factor), 4),
        "alphaMode": str(alpha_mode or "OPAQUE"),
        "source": str(source or "FALLBACK_COLOR"),
    }


# ---------------------------------------------------------------------------
# Blender-dependent material extraction, Cycles baking & export context
# ---------------------------------------------------------------------------

try:
    import bpy  # type: ignore
    _HAS_BPY = True
except ImportError:  # pragma: no cover
    bpy = None
    _HAS_BPY = False


if _HAS_BPY:
    _SHADER_BSDF_TYPES = {
        "BSDF_PRINCIPLED",
        "BSDF_DIFFUSE",
        "BSDF_TOON",
        "BSDF_GLOSSY",
        "BSDF_SHEEN",
        "BSDF_GLASS",
        "BSDF_TRANSLUCENT",
        "BSDF_REFRACTION",
        "BSDF_HAIR",
        "BSDF_HAIR_PRINCIPLED",
        "SUBSURFACE_SCATTERING",
        "EEVEE_SPECULAR",
    }

    def _same_path(a: str, b: str) -> bool:
        try:
            return os.path.normcase(os.path.abspath(a)) == os.path.normcase(os.path.abspath(b))
        except (TypeError, ValueError, OSError):
            return False

    def _is_valid_blender_image(img) -> bool:
        if img is None:
            return False
        if getattr(img, "source", "") in {"VIEWER", "GENERATED"} and img.name in {"Render Result", "Viewer Node"}:
            return False
        if getattr(img, "packed_file", None) is not None:
            return True
        size = getattr(img, "size", (0, 0))
        if len(size) >= 2 and size[0] > 0 and size[1] > 0:
            return True
        fp = getattr(img, "filepath", "") or ""
        if fp:
            abs_fp = bpy.path.abspath(fp)
            if os.path.isfile(abs_fp):
                return True
        return False

    def _active_output_node(node_tree):
        if node_tree is None:
            return None
        fallback = None
        for n in node_tree.nodes:
            if n.type == "OUTPUT_MATERIAL":
                if getattr(n, "is_active_output", False):
                    return n
                if fallback is None:
                    fallback = n
        return fallback

    def _extract_node_tree_images(mat) -> dict:
        """Recursively traverse ``mat.node_tree`` upstream from Material Output to find textures."""
        found = {}
        if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            return found

        out_node = _active_output_node(mat.node_tree)
        visited = set()

        def walk(nt, node, role: str):
            if nt is None or node is None:
                return
            key = (nt.as_pointer(), node.name, role)
            if key in visited:
                return
            visited.add(key)

            if node.type == "TEX_IMAGE":
                img = getattr(node, "image", None)
                if _is_valid_blender_image(img):
                    slot = role or "base_color"
                    if slot not in found:
                        found[slot] = img
                return

            if node.type == "GROUP" and getattr(node, "node_tree", None) is not None:
                g_nt = node.node_tree
                for gn in g_nt.nodes:
                    if gn.type == "GROUP_OUTPUT":
                        for gin in gn.inputs:
                            if gin.is_linked:
                                next_role = classify_socket_role(gin.name, "GROUP") or role or "base_color"
                                for lk in gin.links:
                                    walk(g_nt, lk.from_node, next_role)
                # Also follow external inputs connected into the group node
                for inp in node.inputs:
                    if inp.is_linked:
                        next_role = classify_socket_role(inp.name, "GROUP") or role or "base_color"
                        for lk in inp.links:
                            walk(nt, lk.from_node, next_role)
                return

            for inp in node.inputs:
                if not inp.is_linked:
                    continue
                if node.type == "OUTPUT_MATERIAL":
                    if inp.name not in {"Surface", "表面"}:
                        continue
                    next_role = "base_color"
                elif node.type == "EMISSION":
                    # Treat top-level Emission Color as albedo (common in NPR / bake graphs)
                    next_role = role if role == "emission" else "base_color"
                elif node.type in {"NORMAL_MAP", "BUMP"}:
                    next_role = "normal"
                elif node.type == "BSDF_PRINCIPLED":
                    next_role = classify_socket_role(inp.name, "BSDF_PRINCIPLED")
                    if not next_role:
                        continue
                else:
                    next_role = classify_socket_role(inp.name, node.type) or role or "base_color"

                for lk in inp.links:
                    walk(nt, lk.from_node, next_role)

        if out_node is not None:
            walk(mat.node_tree, out_node, "base_color")

        # Fallback: scan any TEX_IMAGE inside the material if Surface walk missed it
        if "base_color" not in found:
            for n in mat.node_tree.nodes:
                if n.type == "TEX_IMAGE" and _is_valid_blender_image(n.image):
                    found["base_color"] = n.image
                    break
        return found

    def _material_uses_ao_node(mat) -> bool:
        if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            return False
        seen = set()
        stack = [mat.node_tree]
        while stack:
            nt = stack.pop()
            if nt is None or nt.as_pointer() in seen:
                continue
            seen.add(nt.as_pointer())
            for n in nt.nodes:
                if n.type == "AMBIENT_OCCLUSION":
                    return True
                if n.type == "GROUP" and n.node_tree is not None:
                    stack.append(n.node_tree)
        return False

    def _classify_material_surface_kind(mat) -> str:
        """Return ``'EMIT'`` if material outputs pure emission/color, else ``'BSDF'``."""
        if mat is None or not getattr(mat, "use_nodes", False) or mat.node_tree is None:
            return "BSDF"
        out_node = _active_output_node(mat.node_tree)
        if out_node is None:
            return "BSDF"
        surf = out_node.inputs.get("Surface") or (out_node.inputs[0] if out_node.inputs else None)
        if surf is None or not surf.is_linked:
            return "BSDF"
        seen = set()
        stack = [surf.links[0]]
        has_bsdf = False
        has_emit = False
        while stack:
            lk = stack.pop()
            fn = lk.from_node
            fs = lk.from_socket
            if fn is None or fn.name in seen:
                continue
            seen.add(fn.name)
            if fn.type == "EMISSION":
                has_emit = True
            elif fn.type in _SHADER_BSDF_TYPES:
                has_bsdf = True
            elif fn.type in {"MIX_SHADER", "ADD_SHADER"}:
                for inp in fn.inputs:
                    if inp.type == "SHADER" and inp.is_linked:
                        stack.extend(inp.links)
            elif getattr(fs, "type", "") in {"RGBA", "VECTOR", "VALUE"}:
                # Direct Color/Value connected to Surface evaluates as implicit Emission(strength=1)
                has_emit = True
            else:
                has_bsdf = True
        if has_emit and not has_bsdf:
            return "EMIT"
        if has_bsdf and not has_emit:
            return "BSDF"
        return "MIXED"

    def _sample_fallback_color(mat) -> tuple:
        if mat is None:
            return (0.8, 0.8, 0.8, 1.0)
        if getattr(mat, "use_nodes", False) and mat.node_tree is not None:
            for n in mat.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    bc = n.inputs.get("Base Color")
                    if bc is not None and not bc.is_linked:
                        dv = tuple(float(x) for x in bc.default_value)
                        return dv if len(dv) == 4 else (dv[0], dv[1], dv[2], 1.0)
            for n in mat.node_tree.nodes:
                if n.type == "EMISSION":
                    col = n.inputs.get("Color")
                    if col is not None and not col.is_linked:
                        dv = tuple(float(x) for x in col.default_value)
                        return dv if len(dv) == 4 else (dv[0], dv[1], dv[2], 1.0)
        dc = tuple(float(x) for x in getattr(mat, "diffuse_color", (0.8, 0.8, 0.8, 1.0)))
        return dc if len(dc) == 4 else (dc[0], dc[1], dc[2], 1.0)

    def _used_material_indices(mesh_obj) -> list[int]:
        me = mesh_obj.data
        n_slots = len(mesh_obj.material_slots)
        if n_slots == 0 or len(me.polygons) == 0:
            return []
        idx_buf = [0] * len(me.polygons)
        me.polygons.foreach_get("material_index", idx_buf)
        used = sorted({i for i in idx_buf if 0 <= i < n_slots})
        return used

    def _stage_texture_file(
        textures_dir: str,
        preferred_stem: str,
        src_path: str = "",
        image_obj=None,
        overwrite_existing: bool = False,
    ) -> tuple[str, str]:
        """Ensure a texture exists inside ``textures_dir`` and return ``(abs_path, rel_posix)``.

        Never overwrites an already-existing curated file in ``textures_dir`` unless
        ``overwrite_existing=True``.
        """
        os.makedirs(textures_dir, exist_ok=True)
        resolved_src = ""
        if src_path and os.path.isfile(src_path):
            resolved_src = os.path.abspath(src_path)
        elif image_obj is not None and getattr(image_obj, "filepath", ""):
            cand = bpy.path.abspath(image_obj.filepath)
            if os.path.isfile(cand):
                resolved_src = os.path.abspath(cand)

        if resolved_src:
            orig_name = os.path.basename(resolved_src)
            stem, ext = os.path.splitext(orig_name)
            if not ext or ext.lower() not in _EXT_RANK:
                ext = ".png"
            safe_stem = sanitize_filename(stem or preferred_stem)
            dst_name = safe_stem + ext
            dst_path = os.path.abspath(os.path.join(textures_dir, dst_name))
            if _same_path(resolved_src, dst_path):
                return dst_path, f"Textures/{dst_name}"
            if os.path.isfile(dst_path) and not overwrite_existing:
                return dst_path, f"Textures/{dst_name}"
            shutil.copy2(resolved_src, dst_path)
            return dst_path, f"Textures/{dst_name}"

        if image_obj is not None:
            safe_stem = sanitize_filename(preferred_stem or _BLENDER_DUP_SUFFIX_RE.sub("", image_obj.name))
            dst_name = safe_stem + ".png"
            dst_path = os.path.abspath(os.path.join(textures_dir, dst_name))
            if os.path.isfile(dst_path) and not overwrite_existing:
                return dst_path, f"Textures/{dst_name}"
            packed = getattr(image_obj, "packed_file", None)
            if packed is not None and getattr(packed, "data", None):
                # Write packed bytes directly when they are already PNG/JPEG/TGA
                data = packed.data
                ext = ".png"
                if data[:3] == b"\xff\xd8\xff":
                    ext = ".jpg"
                dst_name = safe_stem + ext
                dst_path = os.path.abspath(os.path.join(textures_dir, dst_name))
                if not (os.path.isfile(dst_path) and not overwrite_existing):
                    with open(dst_path, "wb") as f:
                        f.write(data)
                return dst_path, f"Textures/{dst_name}"
            # Generated/in-memory image -> save as PNG cleanly
            prev_fp = image_obj.filepath_raw
            prev_fmt = image_obj.file_format
            try:
                image_obj.filepath_raw = dst_path
                image_obj.file_format = "PNG"
                image_obj.save()
            finally:
                image_obj.filepath_raw = prev_fp
                image_obj.file_format = prev_fmt
            return dst_path, f"Textures/{dst_name}"

        return "", ""

    def _load_image_for_material(abs_path: str, colorspace: str, temp_images: list):
        img = bpy.data.images.load(abs_path, check_existing=False)
        img.filepath = abs_path
        try:
            img.colorspace_settings.name = colorspace
        except (AttributeError, TypeError, ValueError):
            pass
        temp_images.append(img)
        return img

    def _set_principled_input(bsdf, names, value):
        for nm in names:
            sock = bsdf.inputs.get(nm)
            if sock is not None:
                try:
                    sock.default_value = value
                except (TypeError, ValueError):
                    pass
                return sock
        return None

    def _create_principled_material(
        mat_name: str,
        channel_paths: dict,
        base_color=(1.0, 1.0, 1.0, 1.0),
        roughness: float = 0.85,
        metallic: float = 0.0,
        temp_materials: list | None = None,
        temp_images: list | None = None,
    ):
        """Create a clean FBX/glTF/Unity-compatible ``Image Texture -> Principled BSDF`` material."""
        mat = bpy.data.materials.new(name=mat_name)
        mat.use_nodes = True
        if temp_materials is not None:
            temp_materials.append(mat)

        has_base_tex = bool(channel_paths.get("base_color"))
        color_val = (1.0, 1.0, 1.0, 1.0) if has_base_tex else tuple(float(x) for x in base_color[:4])
        mat.diffuse_color = color_val
        mat.roughness = float(roughness)
        mat.metallic = float(metallic)

        nt = mat.node_tree
        nt.nodes.clear()
        out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        out_node.location = (360, 0)
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        bsdf.location = (40, 0)
        nt.links.new(bsdf.outputs[0], out_node.inputs[0])

        _set_principled_input(bsdf, ("Base Color", "基础色"), color_val)
        _set_principled_input(bsdf, ("Roughness", "糙度"), float(roughness))
        _set_principled_input(bsdf, ("Metallic", "金属度"), float(metallic))
        _set_principled_input(bsdf, ("Specular IOR Level", "Specular", "高光"), 0.1)

        img_list = temp_images if temp_images is not None else []
        y_pos = 240

        def add_tex(path: str, label: str, colorspace: str):
            nonlocal y_pos
            tn = nt.nodes.new("ShaderNodeTexImage")
            tn.label = label
            tn.location = (-360, y_pos)
            y_pos -= 280
            tn.image = _load_image_for_material(path, colorspace, img_list)
            return tn

        bc_path = channel_paths.get("base_color", "")
        if bc_path and os.path.isfile(bc_path):
            tn = add_tex(bc_path, "Base Color", "sRGB")
            bc_sock = bsdf.inputs.get("Base Color") or bsdf.inputs[0]
            nt.links.new(tn.outputs["Color"], bc_sock)
            nt.nodes.active = tn

        nm_path = channel_paths.get("normal", "")
        if nm_path and os.path.isfile(nm_path):
            tn = add_tex(nm_path, "Normal", "Non-Color")
            nmap = nt.nodes.new("ShaderNodeNormalMap")
            nmap.location = (-120, tn.location.y)
            nt.links.new(tn.outputs["Color"], nmap.inputs["Color"])
            nsock = bsdf.inputs.get("Normal")
            if nsock is not None:
                nt.links.new(nmap.outputs["Normal"], nsock)

        rg_path = channel_paths.get("roughness", "")
        if rg_path and os.path.isfile(rg_path):
            tn = add_tex(rg_path, "Roughness", "Non-Color")
            rsock = bsdf.inputs.get("Roughness")
            if rsock is not None:
                nt.links.new(tn.outputs["Color"], rsock)

        mt_path = channel_paths.get("metallic", "")
        if mt_path and os.path.isfile(mt_path):
            tn = add_tex(mt_path, "Metallic", "Non-Color")
            msock = bsdf.inputs.get("Metallic")
            if msock is not None:
                nt.links.new(tn.outputs["Color"], msock)

        em_path = channel_paths.get("emission", "")
        if em_path and os.path.isfile(em_path) and not _same_path(em_path, bc_path):
            tn = add_tex(em_path, "Emission", "sRGB")
            esock = bsdf.inputs.get("Emission Color") or bsdf.inputs.get("Emission")
            if esock is not None:
                nt.links.new(tn.outputs["Color"], esock)
                _set_principled_input(bsdf, ("Emission Strength",), 1.0)

        al_path = channel_paths.get("alpha", "")
        if al_path and os.path.isfile(al_path):
            tn = add_tex(al_path, "Alpha", "Non-Color")
            asock = bsdf.inputs.get("Alpha")
            if asock is not None:
                out_s = tn.outputs.get("Alpha") if _same_path(al_path, bc_path) else tn.outputs["Color"]
                nt.links.new(out_s, asock)

        return mat

    def _has_enabled_cycles_gpu(context) -> bool:
        try:
            addon = context.preferences.addons.get("cycles")
            if addon is None:
                return False
            cprefs = addon.preferences
            ctype = str(getattr(cprefs, "compute_device_type", "NONE") or "NONE")
            if ctype in {"", "NONE"}:
                return False
            for dev in getattr(cprefs, "devices", ()):
                if getattr(dev, "use", False) and str(getattr(dev, "type", "CPU")) != "CPU":
                    return True
        except Exception:
            return False
        return False

    def _rewire_bsdf_to_emission_copy(orig_mat):
        """Duplicate ``orig_mat`` and route BSDF Base Color into Emission for unified unlit baking."""
        dup = orig_mat.copy()
        if not dup.use_nodes or dup.node_tree is None:
            dup.use_nodes = True
        nt = dup.node_tree
        out_node = _active_output_node(nt)
        if out_node is None:
            out_node = nt.nodes.new("ShaderNodeOutputMaterial")
        surf = out_node.inputs.get("Surface") or out_node.inputs[0]
        if _classify_material_surface_kind(dup) == "EMIT":
            return dup

        src_bsdf = None
        for n in nt.nodes:
            if n.type in _SHADER_BSDF_TYPES:
                src_bsdf = n
                if n.type == "BSDF_PRINCIPLED":
                    break
        emit = nt.nodes.new("ShaderNodeEmission")
        emit.inputs["Strength"].default_value = 1.0
        if src_bsdf is not None:
            bc = src_bsdf.inputs.get("Base Color") or src_bsdf.inputs.get("Color")
            if bc is not None and bc.is_linked:
                nt.links.new(bc.links[0].from_socket, emit.inputs["Color"])
            elif bc is not None:
                emit.inputs["Color"].default_value = tuple(bc.default_value)
            else:
                emit.inputs["Color"].default_value = _sample_fallback_color(orig_mat)
        else:
            emit.inputs["Color"].default_value = _sample_fallback_color(orig_mat)
        for lk in list(surf.links):
            nt.links.remove(lk)
        nt.links.new(emit.outputs["Emission"], surf)
        return dup

    def _bake_mesh_albedo_cycles(
        context,
        mesh_obj,
        dst_png_path: str,
        resolution: int = 2048,
        margin: int = 8,
        bake_type: str = "AUTO",
    ) -> tuple[bool, str]:
        """Non-destructively bake ``mesh_obj``'s active shaders to an RGBA PNG via Cycles.

        Saves exact raw linear->sRGB pixels via ``img.save()`` so AgX/Filmic view
        transforms do not alter albedo brightness.
        """
        scene = context.scene
        res = int(max(128, min(int(resolution), 8192)))
        mrg = int(max(0, min(int(margin), 64)))
        btype_req = str(bake_type or "AUTO").upper()

        used_indices = _used_material_indices(mesh_obj)
        used_mats = []
        seen_mat_ptrs = set()
        for si in used_indices:
            m = mesh_obj.material_slots[si].material
            if m is not None and m.as_pointer() not in seen_mat_ptrs:
                seen_mat_ptrs.add(m.as_pointer())
                used_mats.append(m)
        if not used_mats:
            return False, "mesh has no assigned materials"

        has_ao = any(_material_uses_ao_node(m) for m in used_mats)
        kinds = {_classify_material_surface_kind(m) for m in used_mats}

        use_mixed_emit_copies = False
        if btype_req == "EMIT":
            cycles_bake_type = "EMIT"
            pass_filter = set()
        elif btype_req == "DIFFUSE":
            cycles_bake_type = "DIFFUSE"
            pass_filter = {"COLOR"}
        elif btype_req == "COMBINED":
            cycles_bake_type = "COMBINED"
            pass_filter = {"DIRECT", "INDIRECT", "DIFFUSE", "GLOSSY", "TRANSMISSION", "EMIT"}
        else:
            if kinds == {"EMIT"}:
                cycles_bake_type = "EMIT"
                pass_filter = set()
            elif kinds == {"BSDF"}:
                cycles_bake_type = "DIFFUSE"
                pass_filter = {"COLOR"}
            else:
                cycles_bake_type = "EMIT"
                pass_filter = set()
                use_mixed_emit_copies = True

        # Save scene & object state
        prev_engine = scene.render.engine
        prev_active = context.view_layer.objects.active
        prev_selected = list(context.selected_objects)
        prev_hide_render = mesh_obj.hide_render
        prev_hide_viewport = mesh_obj.hide_viewport
        prev_hide_get = mesh_obj.hide_get()
        prev_bake_margin = scene.render.bake.margin
        prev_bake_clear = scene.render.bake.use_clear
        prev_bake_direct = scene.render.bake.use_pass_direct
        prev_bake_indirect = scene.render.bake.use_pass_indirect
        prev_bake_color = scene.render.bake.use_pass_color
        prev_bake_selected_to_active = scene.render.bake.use_selected_to_active
        prev_margin_type = getattr(scene.render.bake, "margin_type", None)

        prev_cycles_device = None
        prev_cycles_samples = None
        prev_cycles_denoise = None
        prev_cycles_adaptive = None
        prev_cycles_bake_type = None

        temp_uv_name = None
        bake_img = None
        injected_nodes = []  # (node_tree, temp_node, prev_active_node, prev_use_nodes, mat)
        saved_slots = None
        temp_dup_mats = []

        try:
            scene.render.engine = "CYCLES"
        except (TypeError, ValueError, RuntimeError) as exc:
            return False, f"Cycles render engine unavailable: {exc}"

        try:
            cycles = scene.cycles
            prev_cycles_device = cycles.device
            prev_cycles_samples = cycles.samples
            prev_cycles_denoise = getattr(cycles, "use_denoising", None)
            prev_cycles_adaptive = getattr(cycles, "use_adaptive_sampling", None)
            prev_cycles_bake_type = getattr(cycles, "bake_type", None)

            cycles.device = "GPU" if _has_enabled_cycles_gpu(context) else "CPU"
            if cycles_bake_type == "COMBINED":
                cycles.samples = 16
            elif has_ao:
                cycles.samples = 8
            else:
                cycles.samples = 2
            if prev_cycles_denoise is not None:
                cycles.use_denoising = False
            if prev_cycles_adaptive is not None:
                cycles.use_adaptive_sampling = False
            if prev_cycles_bake_type is not None:
                try:
                    cycles.bake_type = cycles_bake_type
                except (TypeError, ValueError):
                    pass

            rb = scene.render.bake
            rb.margin = mrg
            rb.use_clear = True
            rb.use_selected_to_active = False
            if prev_margin_type is not None:
                try:
                    rb.margin_type = "ADJACENT_FACES"
                except (TypeError, ValueError):
                    pass
            if cycles_bake_type == "DIFFUSE":
                rb.use_pass_direct = False
                rb.use_pass_indirect = False
                rb.use_pass_color = True

            # Ensure object is visible & solely selected in OBJECT mode
            if prev_active is not None and getattr(prev_active, "mode", "OBJECT") != "OBJECT":
                try:
                    bpy.ops.object.mode_set(mode="OBJECT")
                except (RuntimeError, TypeError):
                    pass
            mesh_obj.hide_render = False
            mesh_obj.hide_viewport = False
            mesh_obj.hide_set(False)
            for o in list(context.selected_objects):
                o.select_set(False)
            mesh_obj.select_set(True)
            context.view_layer.objects.active = mesh_obj

            # Auto-unwrap into active UV only if mesh has zero UV layers
            if len(mesh_obj.data.uv_layers) == 0:
                uv_layer = mesh_obj.data.uv_layers.new(name="RBS_AutoBakeUV")
                mesh_obj.data.uv_layers.active = uv_layer
                temp_uv_name = uv_layer.name
                bpy.ops.object.mode_set(mode="EDIT")
                bpy.ops.mesh.select_all(action="SELECT")
                bpy.ops.uv.smart_project(angle_limit=1.15192, island_margin=0.01)
                bpy.ops.object.mode_set(mode="OBJECT")

            # Prepare transparent RGBA bake target image
            os.makedirs(os.path.dirname(os.path.abspath(dst_png_path)), exist_ok=True)
            bake_img = bpy.data.images.new(
                name=f"__rbs_bake_{sanitize_filename(mesh_obj.name)}",
                width=res,
                height=res,
                alpha=True,
                float_buffer=False,
            )
            bake_img.generated_color = (0.0, 0.0, 0.0, 0.0)
            try:
                bake_img.colorspace_settings.name = "sRGB"
            except (AttributeError, TypeError, ValueError):
                pass

            target_mats = used_mats
            if use_mixed_emit_copies:
                saved_slots = [(s.link, s.material) for s in mesh_obj.material_slots]
                remap = {}
                for m in used_mats:
                    dm = _rewire_bsdf_to_emission_copy(m)
                    temp_dup_mats.append(dm)
                    remap[m.as_pointer()] = dm
                for si in used_indices:
                    s = mesh_obj.material_slots[si]
                    if s.material is not None and s.material.as_pointer() in remap:
                        s.material = remap[s.material.as_pointer()]
                target_mats = temp_dup_mats

            for m in target_mats:
                prev_use = bool(m.use_nodes)
                if not m.use_nodes:
                    m.use_nodes = True
                nt = m.node_tree
                prev_act_node = nt.nodes.active
                tn = nt.nodes.new("ShaderNodeTexImage")
                tn.name = "__rbs_bake_target__"
                tn.image = bake_img
                tn.select = True
                nt.nodes.active = tn
                injected_nodes.append((nt, tn, prev_act_node, prev_use, m))

            bake_kwargs = {
                "type": cycles_bake_type,
                "margin": mrg,
                "use_clear": True,
                "use_selected_to_active": False,
            }
            if pass_filter:
                bake_kwargs["pass_filter"] = pass_filter

            try:
                bpy.ops.object.bake(**bake_kwargs)
            except RuntimeError:
                if cycles.device == "GPU":
                    cycles.device = "CPU"
                    bpy.ops.object.bake(**bake_kwargs)
                else:
                    raise

            bake_img.filepath_raw = os.path.abspath(dst_png_path)
            bake_img.file_format = "PNG"
            bake_img.save()
            return True, f"CYCLES_{cycles_bake_type}_{res}"

        except Exception as exc:
            return False, str(exc)

        finally:
            for nt, tn, prev_act_node, prev_use, m in reversed(injected_nodes):
                try:
                    nt.nodes.remove(tn)
                except (ReferenceError, RuntimeError, ValueError):
                    pass
                try:
                    nt.nodes.active = prev_act_node
                except (ReferenceError, RuntimeError, TypeError):
                    pass
                if not prev_use:
                    try:
                        m.use_nodes = False
                    except (ReferenceError, RuntimeError):
                        pass

            if saved_slots is not None:
                for si, (link_mode, mat_ref) in enumerate(saved_slots):
                    if si < len(mesh_obj.material_slots):
                        try:
                            mesh_obj.material_slots[si].link = link_mode
                            mesh_obj.material_slots[si].material = mat_ref
                        except (ReferenceError, RuntimeError):
                            pass

            for dm in temp_dup_mats:
                try:
                    bpy.data.materials.remove(dm, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass

            if bake_img is not None:
                try:
                    bpy.data.images.remove(bake_img, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass

            if temp_uv_name is not None:
                # NOTE: keep temp UV only if caller keeps baked material; for simplicity
                # leave auto-created UV out only when bake failed so baked texture matches!
                if not os.path.isfile(dst_png_path):
                    uv = mesh_obj.data.uv_layers.get(temp_uv_name)
                    if uv is not None:
                        mesh_obj.data.uv_layers.remove(uv)

            try:
                cycles = scene.cycles
                if prev_cycles_device is not None:
                    cycles.device = prev_cycles_device
                if prev_cycles_samples is not None:
                    cycles.samples = prev_cycles_samples
                if prev_cycles_denoise is not None:
                    cycles.use_denoising = prev_cycles_denoise
                if prev_cycles_adaptive is not None:
                    cycles.use_adaptive_sampling = prev_cycles_adaptive
                if prev_cycles_bake_type is not None:
                    try:
                        cycles.bake_type = prev_cycles_bake_type
                    except (TypeError, ValueError):
                        pass
            except Exception:
                pass

            rb = scene.render.bake
            rb.margin = prev_bake_margin
            rb.use_clear = prev_bake_clear
            rb.use_pass_direct = prev_bake_direct
            rb.use_pass_indirect = prev_bake_indirect
            rb.use_pass_color = prev_bake_color
            rb.use_selected_to_active = prev_bake_selected_to_active
            if prev_margin_type is not None:
                try:
                    rb.margin_type = prev_margin_type
                except (TypeError, ValueError):
                    pass

            scene.render.engine = prev_engine
            mesh_obj.hide_render = prev_hide_render
            mesh_obj.hide_viewport = prev_hide_viewport
            mesh_obj.hide_set(prev_hide_get)
            for o in list(context.selected_objects):
                try:
                    o.select_set(False)
                except (ReferenceError, RuntimeError):
                    pass
            for o in prev_selected:
                try:
                    if o.name in context.view_layer.objects:
                        o.select_set(True)
                except (ReferenceError, RuntimeError):
                    pass
            try:
                if prev_active is not None and prev_active.name in context.view_layer.objects:
                    context.view_layer.objects.active = prev_active
            except (ReferenceError, RuntimeError):
                pass

    def _apply_material_pipeline_to_meshes(
        context,
        mesh_objs: list,
        out_dir: str,
        material_mode: str = "TEXTURE_OR_BAKE",
        texture_dir: str = "",
        bake_resolution: int = 2048,
        bake_margin: int = 8,
        bake_type: str = "AUTO",
        track_temps: bool = True,
    ):
        """Convert each mesh's materials to clean texture-backed ``Principled BSDF`` slots.

        Returns ``(manifest, issues, saved_mesh_states, temp_materials, temp_images)``.
        """
        mode = str(material_mode or "TEXTURE_OR_BAKE").upper()
        manifest = []
        issues = []
        saved_states = []
        temp_materials = [] if track_temps else None
        temp_images = [] if track_temps else None

        if mode == "KEEP_ORIGINAL" or not mesh_objs:
            for obj in mesh_objs:
                for si in _used_material_indices(obj):
                    m = obj.material_slots[si].material
                    if m is None:
                        continue
                    manifest.append(make_material_manifest_entry(
                        mesh_name=obj.name,
                        material_name=m.name,
                        slot_index=si,
                        base_color_factor=_sample_fallback_color(m),
                        source="KEEP_ORIGINAL",
                    ))
            return manifest, issues, saved_states, temp_materials or [], temp_images or []

        resolved_out = os.path.abspath(out_dir) if out_dir else os.getcwd()
        textures_dir = os.path.join(resolved_out, "Textures")
        blend_dir = os.path.dirname(bpy.data.filepath) if bpy.data.filepath else ""
        exp_dir = bpy.path.abspath(texture_dir) if texture_dir else ""
        search_dirs = build_texture_search_dirs(resolved_out, blend_dir=blend_dir, explicit_dir=exp_dir)
        tex_index = index_texture_files(search_dirs)

        used_mat_names = set()

        def unique_mat_name(preferred: str) -> str:
            base = preferred or "MAT_Mesh"
            cand = base
            i = 1
            while cand in used_mat_names:
                i += 1
                cand = f"{base}_{i}"
            used_mat_names.add(cand)
            return cand

        # Track meshes sharing the same Mesh datablock so we only save/modify each once
        processed_mesh_data = set()

        for obj in mesh_objs:
            if obj.type != "MESH" or obj.data is None:
                continue
            me = obj.data
            if me.as_pointer() in processed_mesh_data:
                continue
            processed_mesh_data.add(me.as_pointer())

            used_indices = _used_material_indices(obj)
            if not used_indices:
                continue

            # Snapshot original mesh material state for lossless restore
            orig_data_mats = list(me.materials)
            orig_slot_links = [(s.link, s.material) for s in obj.material_slots]
            orig_poly_idx = [0] * len(me.polygons)
            me.polygons.foreach_get("material_index", orig_poly_idx)
            orig_uv_names = [uv.name for uv in me.uv_layers]
            saved_states.append((obj, me, orig_data_mats, orig_slot_links, orig_poly_idx, orig_uv_names))

            mesh_stem = sanitize_filename(obj.name)
            mesh_mat_name = unique_mat_name(f"MAT_{mesh_stem}")

            # --- Path 1: FORCE_BAKE (bake entire mesh directly from current Blender shaders) ---
            if mode == "FORCE_BAKE":
                baked_abs = os.path.abspath(os.path.join(textures_dir, f"{mesh_stem}.png"))
                ok, detail = _bake_mesh_albedo_cycles(
                    context, obj, baked_abs,
                    resolution=bake_resolution, margin=bake_margin, bake_type=bake_type,
                )
                if ok and os.path.isfile(baked_abs):
                    rel_tex = f"Textures/{mesh_stem}.png"
                    pmat = _create_principled_material(
                        mesh_mat_name, {"base_color": baked_abs},
                        temp_materials=temp_materials, temp_images=temp_images,
                    )
                    me.materials.clear()
                    me.materials.append(pmat)
                    if len(obj.material_slots) > 0:
                        obj.material_slots[0].link = "DATA"
                    me.polygons.foreach_set("material_index", [0] * len(me.polygons))
                    me.update()
                    manifest.append(make_material_manifest_entry(
                        mesh_name=obj.name,
                        material_name=pmat.name,
                        slot_index=0,
                        base_color_tex=rel_tex,
                        source="BAKED",
                    ))
                    continue
                issues.append({
                    "level": "WARNING",
                    "code": "MATERIAL_BAKE_FAILED",
                    "message": f"Failed to bake mesh '{obj.name}' ({detail}); falling back to texture/color lookup.",
                    "objectName": obj.name,
                })

            # --- Path 2: Inspect existing node images & directory textures ---
            mesh_atlas_hit = match_texture_for_name(obj.name, tex_index, allow_prefix_strip=False)
            slot_node_imgs = {}
            slot_dir_hits = {}
            for si in used_indices:
                m = obj.material_slots[si].material
                if m is None:
                    continue
                n_imgs = _extract_node_tree_images(m)
                if n_imgs:
                    slot_node_imgs[si] = n_imgs
                d_hit = match_texture_for_name(m.name, tex_index, allow_prefix_strip=True)
                if d_hit:
                    slot_dir_hits[si] = d_hit

            # Collapse entire mesh to 1 clean atlas Principled material if a per-mesh atlas exists
            # AND either (a) no slot has a unique non-atlas image, or (b) all node/dir hits match the same atlas stem.
            can_collapse_to_mesh_atlas = False
            if mesh_atlas_hit:
                atlas_stem_l = os.path.splitext(os.path.basename(mesh_atlas_hit))[0].lower()
                has_distinct_slot_tex = False
                for si in used_indices:
                    ni = slot_node_imgs.get(si, {}).get("base_color")
                    if ni is not None:
                        n_fp = bpy.path.abspath(ni.filepath) if getattr(ni, "filepath", "") else ni.name
                        n_stem_l = os.path.splitext(os.path.basename(n_fp))[0].lower()
                        n_stem_l = _BLENDER_DUP_SUFFIX_RE.sub("", n_stem_l)
                        if n_stem_l and n_stem_l != atlas_stem_l:
                            has_distinct_slot_tex = True
                            break
                    dh = slot_dir_hits.get(si, "")
                    if dh and os.path.splitext(os.path.basename(dh))[0].lower() != atlas_stem_l:
                        has_distinct_slot_tex = True
                        break
                can_collapse_to_mesh_atlas = not has_distinct_slot_tex

            if can_collapse_to_mesh_atlas:
                abs_tex, rel_tex = _stage_texture_file(
                    textures_dir, mesh_stem, src_path=mesh_atlas_hit, overwrite_existing=False,
                )
                pmat = _create_principled_material(
                    mesh_mat_name, {"base_color": abs_tex},
                    temp_materials=temp_materials, temp_images=temp_images,
                )
                me.materials.clear()
                me.materials.append(pmat)
                if len(obj.material_slots) > 0:
                    obj.material_slots[0].link = "DATA"
                me.polygons.foreach_set("material_index", [0] * len(me.polygons))
                me.update()
                manifest.append(make_material_manifest_entry(
                    mesh_name=obj.name,
                    material_name=pmat.name,
                    slot_index=0,
                    base_color_tex=rel_tex,
                    source="MESH_ATLAS_MATCH",
                ))
                continue

            # If ZERO slots have any texture AND mode == TEXTURE_OR_BAKE, auto-bake the whole mesh!
            any_slot_has_tex = any(
                (slot_node_imgs.get(si, {}).get("base_color") is not None) or bool(slot_dir_hits.get(si))
                for si in used_indices
            )
            if not any_slot_has_tex and mode == "TEXTURE_OR_BAKE":
                baked_abs = os.path.abspath(os.path.join(textures_dir, f"{mesh_stem}.png"))
                ok, detail = _bake_mesh_albedo_cycles(
                    context, obj, baked_abs,
                    resolution=bake_resolution, margin=bake_margin, bake_type=bake_type,
                )
                if ok and os.path.isfile(baked_abs):
                    rel_tex = f"Textures/{mesh_stem}.png"
                    pmat = _create_principled_material(
                        mesh_mat_name, {"base_color": baked_abs},
                        temp_materials=temp_materials, temp_images=temp_images,
                    )
                    me.materials.clear()
                    me.materials.append(pmat)
                    if len(obj.material_slots) > 0:
                        obj.material_slots[0].link = "DATA"
                    me.polygons.foreach_set("material_index", [0] * len(me.polygons))
                    me.update()
                    manifest.append(make_material_manifest_entry(
                        mesh_name=obj.name,
                        material_name=pmat.name,
                        slot_index=0,
                        base_color_tex=rel_tex,
                        source="BAKED",
                    ))
                    continue
                issues.append({
                    "level": "WARNING",
                    "code": "MATERIAL_BAKE_FAILED",
                    "message": f"Auto-bake skipped for mesh '{obj.name}' ({detail}); using fallback solid colors.",
                    "objectName": obj.name,
                })

            # --- Path 3: Per-slot clean Principled BSDF material resolution ---
            new_slot_mats = []
            old_to_new_slot = {}
            for new_si, old_si in enumerate(used_indices):
                orig_m = obj.material_slots[old_si].material
                orig_name = orig_m.name if orig_m is not None else f"{mesh_stem}_{old_si}"
                n_imgs = slot_node_imgs.get(old_si, {})
                ch_abs = {}
                ch_rel = {}
                src_tag = "FALLBACK_COLOR"

                # Stage node-tree images first (all PBR channels)
                for ch, img_obj in n_imgs.items():
                    pref = f"{sanitize_filename(orig_name)}_{ch}" if ch != "base_color" else sanitize_filename(orig_name)
                    a_p, r_p = _stage_texture_file(textures_dir, pref, image_obj=img_obj, overwrite_existing=False)
                    if a_p:
                        ch_abs[ch] = a_p
                        ch_rel[ch] = r_p
                        if ch == "base_color":
                            src_tag = "NODE_IMAGE"

                # Directory material-name match if no node base_color image
                if "base_color" not in ch_abs and slot_dir_hits.get(old_si):
                    a_p, r_p = _stage_texture_file(
                        textures_dir, sanitize_filename(orig_name), src_path=slot_dir_hits[old_si], overwrite_existing=False,
                    )
                    if a_p:
                        ch_abs["base_color"] = a_p
                        ch_rel["base_color"] = r_p
                        src_tag = "MATERIAL_DIR_MATCH"

                # Per-mesh atlas fallback for untextured slot
                if "base_color" not in ch_abs and mesh_atlas_hit:
                    a_p, r_p = _stage_texture_file(
                        textures_dir, mesh_stem, src_path=mesh_atlas_hit, overwrite_existing=False,
                    )
                    if a_p:
                        ch_abs["base_color"] = a_p
                        ch_rel["base_color"] = r_p
                        src_tag = "MESH_ATLAS_MATCH"

                fb_col = (1.0, 1.0, 1.0, 1.0) if "base_color" in ch_abs else _sample_fallback_color(orig_m)
                out_mat_name = unique_mat_name(orig_name)
                pmat = _create_principled_material(
                    out_mat_name, ch_abs, base_color=fb_col,
                    temp_materials=temp_materials, temp_images=temp_images,
                )
                new_slot_mats.append(pmat)
                old_to_new_slot[old_si] = new_si
                manifest.append(make_material_manifest_entry(
                    mesh_name=obj.name,
                    material_name=pmat.name,
                    slot_index=new_si,
                    base_color_tex=ch_rel.get("base_color", ""),
                    normal_tex=ch_rel.get("normal", ""),
                    roughness_tex=ch_rel.get("roughness", ""),
                    metallic_tex=ch_rel.get("metallic", ""),
                    emission_tex=ch_rel.get("emission", ""),
                    alpha_tex=ch_rel.get("alpha", ""),
                    base_color_factor=fb_col,
                    alpha_mode="BLEND" if ch_rel.get("alpha") else "OPAQUE",
                    source=src_tag,
                ))

            me.materials.clear()
            for pm in new_slot_mats:
                me.materials.append(pm)
            for s in obj.material_slots:
                s.link = "DATA"
            remapped = [old_to_new_slot.get(i, 0) for i in orig_poly_idx]
            me.polygons.foreach_set("material_index", remapped)
            me.update()

        return manifest, issues, saved_states, temp_materials or [], temp_images or []

    class MaterialExportContext(AbstractContextManager):
        """Non-destructively swap mesh materials to texture-backed ``Principled BSDF`` during export."""

        def __init__(
            self,
            context,
            mesh_objs: list,
            out_dir: str,
            material_mode: str = "TEXTURE_OR_BAKE",
            texture_dir: str = "",
            bake_resolution: int = 2048,
            bake_margin: int = 8,
            bake_type: str = "AUTO",
        ):
            self.context = context
            self.mesh_objs = list(mesh_objs)
            self.out_dir = out_dir
            self.material_mode = material_mode
            self.texture_dir = texture_dir
            self.bake_resolution = bake_resolution
            self.bake_margin = bake_margin
            self.bake_type = bake_type
            self.manifest: list[dict] = []
            self.issues: list[dict] = []
            self._saved_states = []
            self._temp_materials = []
            self._temp_images = []

        def __enter__(self):
            (
                self.manifest,
                self.issues,
                self._saved_states,
                self._temp_materials,
                self._temp_images,
            ) = _apply_material_pipeline_to_meshes(
                self.context,
                self.mesh_objs,
                out_dir=self.out_dir,
                material_mode=self.material_mode,
                texture_dir=self.texture_dir,
                bake_resolution=self.bake_resolution,
                bake_margin=self.bake_margin,
                bake_type=self.bake_type,
                track_temps=True,
            )
            return self

        def __exit__(self, *exc):
            for obj, me, orig_data_mats, orig_slot_links, orig_poly_idx, orig_uv_names in reversed(self._saved_states):
                try:
                    me.materials.clear()
                    for m in orig_data_mats:
                        me.materials.append(m)
                    for si, (link_mode, slot_mat) in enumerate(orig_slot_links):
                        if si < len(obj.material_slots):
                            obj.material_slots[si].link = link_mode
                            if link_mode == "OBJECT":
                                obj.material_slots[si].material = slot_mat
                    if len(orig_poly_idx) == len(me.polygons):
                        me.polygons.foreach_set("material_index", orig_poly_idx)
                    # Remove any auto-generated temporary UV layer
                    orig_uv_set = set(orig_uv_names)
                    for uv in list(me.uv_layers):
                        if uv.name not in orig_uv_set and uv.name == "RBS_AutoBakeUV":
                            me.uv_layers.remove(uv)
                    me.update()
                except (ReferenceError, RuntimeError):
                    pass

            for m in self._temp_materials:
                try:
                    bpy.data.materials.remove(m, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
            for img in self._temp_images:
                try:
                    bpy.data.images.remove(img, do_unlink=True)
                except (ReferenceError, RuntimeError):
                    pass
            self._saved_states.clear()
            self._temp_materials.clear()
            self._temp_images.clear()
            return False

    def convert_rig_materials_in_scene(
        context,
        mesh_objs: list,
        out_dir: str,
        material_mode: str = "TEXTURE_OR_BAKE",
        texture_dir: str = "",
        bake_resolution: int = 2048,
        bake_margin: int = 8,
        bake_type: str = "AUTO",
    ) -> tuple[list[dict], list[dict]]:
        """Permanently (with Blender Undo) convert ``mesh_objs`` to texture-backed ``Principled BSDF``."""
        mode = str(material_mode or "TEXTURE_OR_BAKE").upper()
        if mode == "KEEP_ORIGINAL":
            mode = "TEXTURE_OR_BAKE"
        manifest, issues, _saved, _tm, _ti = _apply_material_pipeline_to_meshes(
            context,
            mesh_objs,
            out_dir=out_dir,
            material_mode=mode,
            texture_dir=texture_dir,
            bake_resolution=bake_resolution,
            bake_margin=bake_margin,
            bake_type=bake_type,
            track_temps=False,
        )
        return manifest, issues
