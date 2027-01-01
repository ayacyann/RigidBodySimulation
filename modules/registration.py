"""Registration order for the modular v1.2.0 add-on."""

import bpy

from . import gpu_cache
from .segments import AYARBS_OT_bake_segment

from .core import (
    _PROPERTY_TOOLTIP_TRANSLATIONS,
    _rbs_deferred_repair,
    _rbs_depsgraph_update_post,
    _rbs_frame_change_post,
    _rbs_playback_pre,
    _rbs_playback_post,
    _rbs_playback_save_pre,
    _rbs_playback_save_post,
    _restore_bullet_playback,
    _rbs_load_post,
    _update_static_ik_helpers,
)
from .properties import AYARBS_ChainPreset, AYARBS_Settings
from .selection_sync import (
    AYARBS_OT_resolve_mixed_param,
    register_selection_sync_msgbus,
    reset_selection_sync_state,
    unregister_selection_sync_msgbus,
)
from .ik import (
    AYARBS_OT_create_ik_chain,
    AYARBS_OT_remove_ik,
    AYARBS_OT_remove_ik_selected,
)
from .chain import (
    AYARBS_OT_build_chain,
    AYARBS_OT_apply_collision_layers,
    AYARBS_OT_pick_chain_settings,
    AYARBS_OT_apply_chain_settings,
    AYARBS_OT_toggle_physics_mute,
    AYARBS_OT_reset_body_positions,
    AYARBS_OT_optimize_baked_preview,
    AYARBS_OT_apply_mesh_modifiers,
    AYARBS_OT_create_damped_follow,
    AYARBS_OT_reset_chain_defaults,
    AYARBS_OT_add_chain_preset,
    AYARBS_OT_remove_chain_preset,
    AYARBS_OT_export_chain_presets,
    AYARBS_OT_import_chain_presets,
    AYARBS_OT_toggle_body_proxies,
    AYARBS_OT_remove_chain,
    AYARBS_OT_remove_chain_selected,
)
from .distance_limit import (
    AYARBS_OT_add_distance_limit,
    AYARBS_OT_remove_distance_limit_selected,
    AYARBS_OT_remove_distance_limit,
    AYARBS_OT_remove_all_distance_limits,
    AYARBS_OT_select_distance_limit_bones,
    ensure_distance_overlay_handler,
    remove_distance_overlay_handler,
)
from .colliders import (
    AYARBS_OT_add_colliders,
    AYARBS_OT_toggle_colliders,
    AYARBS_OT_remove_colliders,
    AYARBS_OT_remove_colliders_selected,
)
from .bake import (
    AYARBS_OT_bake_rigid_body_cache,
    AYARBS_OT_delete_bake,
    AYARBS_OT_estimate_bake_cache,
    AYARBS_OT_sync_scene_frame_range,
)
from .frames import (
    AYARBS_OT_bake_to_frames,
    AYARBS_OT_bake_cache_and_frames,
    AYARBS_OT_stop_frames_bake,
    AYARBS_OT_delete_frames_bake,
    AYARBS_OT_delete_rigid_chain_frames,
    AYARBS_OT_delete_segment_chain_frames,
    AYARBS_OT_cleanup_chain_location_keys,
    _rbs_load_pre,
    cancel_active_frames_bake,
)
from .rotation_transfer import (
    AYARBS_OT_add_rotation_transfer,
    AYARBS_OT_remove_rotation_transfer,
    AYARBS_OT_remove_all_rotation_transfer,
)
from .unity_bridge import (
    AYARBS_OT_validate_unity_bridge,
    AYARBS_OT_export_unity_bridge,
    AYARBS_OT_export_unity_physics_only,
    AYARBS_OT_convert_unity_materials,
)
from .unity_livelink import (
    AYARBS_OT_unity_livelink_toggle,
    AYARBS_OT_unity_livelink_push_full,
    AYARBS_OT_unity_livelink_push_patch,
    _rbs_livelink_depsgraph_post,
    _rbs_livelink_frame_change_post,
    _rbs_livelink_load_pre,
    stop_livelink_server,
)
from .gpu_solver import (
    AYARBS_OT_gpu_toggle_preview,
    AYARBS_OT_gpu_reset_state,
    AYARBS_OT_gpu_bake_to_frames,
    _rbs_gpu_load_pre,
    dispose_gpu_caches,
    stop_gpu_preview,
)
from .panel import (
    AYARBS_PT_panel,
    AYARBS_PT_solver,
    AYARBS_PT_chain,
    AYARBS_PT_colliders,
    AYARBS_PT_rig_tools,
    AYARBS_PT_bake,
    AYARBS_PT_unity_bridge,
    AYARBS_PT_remove_all,
)


CLASSES = (
    AYARBS_ChainPreset,
    AYARBS_Settings,
    AYARBS_OT_create_ik_chain,
    AYARBS_OT_build_chain,
    AYARBS_OT_apply_collision_layers,
    AYARBS_OT_pick_chain_settings,
    AYARBS_OT_apply_chain_settings,
    AYARBS_OT_toggle_physics_mute,
    AYARBS_OT_reset_body_positions,
    AYARBS_OT_optimize_baked_preview,
    AYARBS_OT_apply_mesh_modifiers,
    AYARBS_OT_create_damped_follow,
    AYARBS_OT_reset_chain_defaults,
    AYARBS_OT_add_chain_preset,
    AYARBS_OT_remove_chain_preset,
    AYARBS_OT_export_chain_presets,
    AYARBS_OT_import_chain_presets,
    AYARBS_OT_remove_chain_selected,
    AYARBS_OT_add_distance_limit,
    AYARBS_OT_remove_distance_limit_selected,
    AYARBS_OT_remove_distance_limit,
    AYARBS_OT_remove_all_distance_limits,
    AYARBS_OT_select_distance_limit_bones,
    AYARBS_OT_resolve_mixed_param,
    AYARBS_OT_add_colliders,
    AYARBS_OT_toggle_colliders,
    AYARBS_OT_toggle_body_proxies,
    AYARBS_OT_bake_rigid_body_cache,
    AYARBS_OT_estimate_bake_cache,
    AYARBS_OT_delete_bake,
    AYARBS_OT_sync_scene_frame_range,
    AYARBS_OT_bake_segment,
    AYARBS_OT_bake_to_frames,
    AYARBS_OT_bake_cache_and_frames,
    AYARBS_OT_stop_frames_bake,
    AYARBS_OT_delete_frames_bake,
    AYARBS_OT_delete_rigid_chain_frames,
    AYARBS_OT_delete_segment_chain_frames,
    AYARBS_OT_cleanup_chain_location_keys,
    AYARBS_OT_add_rotation_transfer,
    AYARBS_OT_remove_rotation_transfer,
    AYARBS_OT_remove_all_rotation_transfer,
    AYARBS_OT_remove_chain,
    AYARBS_OT_remove_colliders_selected,
    AYARBS_OT_remove_colliders,
    AYARBS_OT_remove_ik,
    AYARBS_OT_remove_ik_selected,
    AYARBS_OT_validate_unity_bridge,
    AYARBS_OT_export_unity_bridge,
    AYARBS_OT_export_unity_physics_only,
    AYARBS_OT_convert_unity_materials,
    AYARBS_OT_unity_livelink_toggle,
    AYARBS_OT_unity_livelink_push_full,
    AYARBS_OT_unity_livelink_push_patch,
    AYARBS_OT_gpu_toggle_preview,
    AYARBS_OT_gpu_reset_state,
    AYARBS_OT_gpu_bake_to_frames,
    AYARBS_PT_panel,
    AYARBS_PT_solver,
    AYARBS_PT_chain,
    AYARBS_PT_colliders,
    AYARBS_PT_rig_tools,
    AYARBS_PT_bake,
    AYARBS_PT_unity_bridge,
    AYARBS_PT_remove_all,
)

# Panel IDs retired in v1.3.1 so hot-upgrading from v1.3.0 inside a running
# Blender session never leaves stale ghost sub-panels behind.
_RETIRED_PANEL_NAMES = (
    "AYARBS_PT_damped_follow",
    "AYARBS_PT_ik",
    "AYARBS_PT_rotation_transfer",
    "AYARBS_PT_gpu_solver",
)


_OWN_PACKAGE_PREFIXES = (
    "RigidBodySimulation",
    "rigid_body_simulation",
)


def _is_own_class(cls):
    """Return whether an RNA class belongs to this add-on's package."""
    module = str(getattr(cls, "__module__", "") or "")
    if any(module == prefix or module.startswith(prefix + ".") for prefix in _OWN_PACKAGE_PREFIXES):
        return True
    # Blender extensions are imported below
    # ``bl_ext.<repository>.<extension_id>``. The repository name is user
    # configurable, so match the stable extension id instead of a fixed
    # repository prefix.
    return module.startswith("bl_ext.") and (
        ".rigid_body_simulation" in module
        and (
            module.endswith(".rigid_body_simulation")
            or ".rigid_body_simulation." in module
        )
        or ".RigidBodySimulation" in module
        and (
            module.endswith(".RigidBodySimulation")
            or ".RigidBodySimulation." in module
        )
    )


def _is_own_handler(handler):
    """Return whether a Blender handler belongs to this add-on package."""
    return _is_own_class(handler)


def _find_registered_class(cls):
    """Find a registered RNA class, including Operator RNA aliases."""
    class_names = [cls.__name__]
    bl_idname = str(getattr(cls, "bl_idname", "") or "")
    if "." in bl_idname:
        operator_group, operator_name = bl_idname.split(".", 1)
        class_names.insert(0, f"{operator_group.upper()}_OT_{operator_name}")

    property_group = getattr(bpy.types, "PropertyGroup", None)
    getter = getattr(property_group, "bl_rna_get_subclass_py", None)
    for class_name in class_names:
        registered = getattr(bpy.types, class_name, None)
        if registered is not None:
            return registered
        if getter is not None:
            try:
                registered = getter(class_name, None)
            except (RuntimeError, TypeError, ValueError):
                registered = None
            if registered is not None:
                return registered
    return None


def _translation_domain():
    """Return the translation key for this Blender extension.

    Under ``bl_ext.<repo>.rigid_body_simulation.modules``, ``split('.')[0]``
    would return ``'bl_ext'`` and collide with unrelated extensions.
    """
    pkg = __package__ or __name__
    return pkg.rsplit(".", 1)[0] if "." in pkg else pkg


def _unregister_translations():
    try:
        bpy.app.translations.unregister(_translation_domain())
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass


def _remove_own_handlers():
    """Remove handlers left by an earlier hot-reloaded copy of this add-on."""
    handler_lists = (
        bpy.app.handlers.load_pre,
        bpy.app.handlers.load_post,
        bpy.app.handlers.animation_playback_pre,
        bpy.app.handlers.animation_playback_post,
        bpy.app.handlers.frame_change_pre,
        bpy.app.handlers.frame_change_post,
        bpy.app.handlers.save_pre,
        bpy.app.handlers.save_post,
        bpy.app.handlers.save_post_fail,
        bpy.app.handlers.undo_post,
        bpy.app.handlers.redo_post,
        bpy.app.handlers.depsgraph_update_post,
    )
    for handlers in handler_lists:
        for handler in tuple(handlers):
            if _is_own_handler(handler):
                try:
                    handlers.remove(handler)
                except (ValueError, RuntimeError):
                    pass

    try:
        unregister_selection_sync_msgbus()
        reset_selection_sync_state()
    except (AttributeError, RuntimeError, ValueError):
        pass

    try:
        remove_distance_overlay_handler()
    except (AttributeError, RuntimeError, ValueError):
        pass

    try:
        stop_livelink_server()
    except (AttributeError, RuntimeError, ValueError, OSError):
        pass

    try:
        cancel_active_frames_bake(revert=False)
    except (AttributeError, RuntimeError, ValueError):
        pass

    try:
        if bpy.app.timers.is_registered(_rbs_deferred_repair):
            bpy.app.timers.unregister(_rbs_deferred_repair)
    except (AttributeError, RuntimeError, ValueError):
        pass


def _remove_scene_property():
    """Remove only this add-on's Scene pointer property, if present."""
    try:
        property_def = bpy.types.Scene.bl_rna.properties.get("rbs_settings")
        fixed_type = getattr(property_def, "fixed_type", None)
        fixed_name = str(
            getattr(fixed_type, "__name__", None)
            or getattr(fixed_type, "identifier", "")
            or ""
        )
        # PointerProperty.fixed_type is an RNA Struct whose __module__ is
        # bpy_types; resolve the registered Python subclass before checking ownership.
        owner_cls = None
        getter = getattr(bpy.types.PropertyGroup, "bl_rna_get_subclass_py", None)
        if callable(getter) and fixed_name:
            try:
                owner_cls = getter(fixed_name, None)
            except (RuntimeError, TypeError, ValueError):
                owner_cls = None
        if owner_cls is None:
            owner_cls = fixed_type
        if not (
            _is_own_class(owner_cls)
            and fixed_name.startswith(("AYARBS_", "RBS_"))
        ):
            return
        del bpy.types.Scene.rbs_settings
    except (AttributeError, RuntimeError, TypeError):
        pass


def _unregister_own_stale_classes():
    """Make repeated enable/reload idempotent without touching other add-ons.

    Blender keeps RNA classes alive when an older copy was reloaded without a
    matching ``unregister()`` call. Looking up classes by their explicit AYA
    namespace lets us remove only classes owned by this add-on; no generic
    ``bl_rna`` scan or foreign ``RBS_*`` class is ever unloaded.
    """
    _unregister_translations()
    _remove_scene_property()
    _remove_own_handlers()
    for legacy_name in _RETIRED_PANEL_NAMES:
        registered = getattr(bpy.types, legacy_name, None)
        if registered is not None and _is_own_class(registered):
            try:
                bpy.utils.unregister_class(registered)
            except (RuntimeError, TypeError, ValueError):
                pass
    for cls in reversed(CLASSES):
        if not cls.__name__.startswith("AYARBS_"):
            continue
        registered = _find_registered_class(cls)
        if registered is None or not _is_own_class(registered):
            continue
        try:
            bpy.utils.unregister_class(registered)
        except (RuntimeError, TypeError, ValueError):
            # The class may belong to a different reload generation or may
            # already have been removed by Blender during extension refresh.
            pass


def register():
    # A Blender extension can be enabled repeatedly without a clean Python
    # interpreter restart. Clear only our own stale RNA classes first.
    _unregister_own_stale_classes()
    try:
        bpy.app.translations.register(_translation_domain(), _PROPERTY_TOOLTIP_TRANSLATIONS)
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.rbs_settings = bpy.props.PointerProperty(type=AYARBS_Settings)
    if _rbs_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_rbs_load_pre)
    if _rbs_gpu_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_rbs_gpu_load_pre)
    if _rbs_livelink_load_pre not in bpy.app.handlers.load_pre:
        bpy.app.handlers.load_pre.append(_rbs_livelink_load_pre)
    if _rbs_load_post not in bpy.app.handlers.load_post:
        bpy.app.handlers.load_post.append(_rbs_load_post)
    for handlers, callback in (
        (bpy.app.handlers.animation_playback_pre, _rbs_playback_pre),
        (bpy.app.handlers.animation_playback_post, _rbs_playback_post),
        (bpy.app.handlers.save_pre, _rbs_playback_save_pre),
        (bpy.app.handlers.save_post, _rbs_playback_save_post),
        (bpy.app.handlers.save_post_fail, _rbs_playback_save_post),
    ):
        if callback not in handlers:
            handlers.append(callback)
    if _rbs_frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_rbs_frame_change_post)
    if _rbs_livelink_frame_change_post not in bpy.app.handlers.frame_change_post:
        bpy.app.handlers.frame_change_post.append(_rbs_livelink_frame_change_post)
    if _update_static_ik_helpers not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_update_static_ik_helpers)
    if _rbs_depsgraph_update_post not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_rbs_depsgraph_update_post)
    if _rbs_livelink_depsgraph_post not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(_rbs_livelink_depsgraph_post)
    ensure_distance_overlay_handler()
    register_selection_sync_msgbus()
    _rbs_load_post(None)
    gpu_cache.register_handlers()
    try:
        bpy.app.timers.register(_rbs_deferred_repair, first_interval=0.1)
    except (RuntimeError, ValueError):
        pass


def unregister():
    _restore_bullet_playback()
    unregister_selection_sync_msgbus()
    reset_selection_sync_state()
    remove_distance_overlay_handler()
    stop_livelink_server()
    stop_gpu_preview()
    gpu_cache.suspend_all()
    dispose_gpu_caches()
    _remove_own_handlers()
    _remove_scene_property()
    for legacy_name in _RETIRED_PANEL_NAMES:
        registered = getattr(bpy.types, legacy_name, None)
        if registered is not None and _is_own_class(registered):
            try:
                bpy.utils.unregister_class(registered)
            except (RuntimeError, TypeError, ValueError):
                pass
    for cls in reversed(CLASSES):
        if not cls.__name__.startswith("AYARBS_"):
            continue
        try:
            bpy.utils.unregister_class(cls)
        except (RuntimeError, TypeError, ValueError):
            pass

    _unregister_translations()
