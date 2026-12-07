# Rigid Body Simulation

> Blender bone-physics helper add-on · **v1.2.0**
>
> Turn bone chains into editable rigid-body simulations, with batch chain creation, anti-explosion max rotation angles, in-place chain tuning, bone colliders, IK binding, damped follow, and local rotation transfer.

![Bone rigid-body simulation](images/所有刚体链的模拟效果.gif)

## Compatibility & Verification

> **v1.2.0** is verified with headless end-to-end automated tests on both **Blender 4.2.1 LTS** and **Blender 5.2.0 LTS** (10/10 passing on both). The codebase is now maintained as a single `modules/` source tree; run `python scripts/build_release.py --out-dir dist --verify` to build all four Add-on and Extension release archives.

## What v1.2.0 adds

### New: Max Rotation Angle (Dual-Layer Anti-Explosion)

- `GENERIC_SPRING` joints align to the child bone's local axes (`Y` along the bone, `X/Z` as the swing plane), avoiding Bullet's `XYZ` Euler gimbal lock on the middle `Y` axis.
- Independent **Max Swing Angle (`X/Z`: `0°–170°`)**, **Max Twist Angle (`Y`: `0°–85°`)**, and **Angular Spring Scale** to separate anti-stretch linear springs from angular bend springs. Built-in preset defaults: Default `45°/15°`, Skirt `40°/10°`, Hair `50°/15°`, Ribbon `65°/25°`.
- Optional **Hard Pose Clamp Fallback**: appends a local `LIMIT_ROTATION` constraint and connects rest-contiguous child bones to their parent tail so bones never flip or detach even during extreme whips.
- Fixes the low-`follow_strength` root damping blowup (`damping * 10000 / follow` replaced with a bounded `0.5x–2.0x` factor).

### New: Workflow Enhancements & UI Polish

- **In-place chain tuning**: **Pick Chain** and **Apply to Chain** update existing chains (including mass, damping, radius, springs, angle limits, and taper) without rebuilding.
- **Root-to-Tip Taper**: collapsible tip multipliers for radius, mass, stiffness, and swing angle.
- **Reversible Mute Physics toggle & cached header stats**: shows chain/body/joint/collider counts and mode (`Physics Active` / `Physics Muted` / `Keyframe Driven`) without per-redraw full-scene scans.
- **Negative Preroll Frames**: cache start/end lowered to `-100000` with a **Sync Timeline** operator that subtracts preroll frames.
- **Cross-project JSON Presets**: export/import custom presets across `.blend` files.
- Restored missing **Delete Selected Bone Chain** and **Defaults** buttons, added top-row **Reset**, added `invoke_confirm` dialogs to all four **Delete All** operators, and localized sub-panel headers.

### Keyframe Bake & Data-Safety Fixes

- **Isolated point caches**: replaced `ptcache.free_bake_all()` / `bake_all()` with `temp_override(point_cache=...)` so Cloth/Particle/SoftBody/Fluid caches stay untouched; probe samples fixed to `5–10` frames; removed duplicate FPS label and added signature-based estimate invalidation.
- **Non-destructive keyframe bake**: merges `[start, end]` only (preserving outside keys, `scale`, and custom properties); adds **Scope** (`Active Armature` / `Selected Chains` / `All Armatures`), **Rotation Only**, **Frame Step**, **New Action** copy, and **Bake Cache & Keyframes** combo button; supports `AXIS_ANGLE`, quaternion sign continuity, identifier escaping, `foreach_set` bulk writes, synchronous background fallback, `SKIP_SAVE` transient flags, and timer rollback on errors.
- **Core fixes**: fixed top-level root `rbs_follow_bone == ""` anchor rotation double-multiplication, suspended `depsgraph` follow callbacks while assembling chains, fixed multi-chain `.001` root joint unparenting on reset, fixed `_proxy_collision_profile` `scale²` bug, fixed Blender 4.2+ Extension translation domain collision (`"bl_ext"`), stopped polluting unrelated rigid-body files on load, and purged orphan generated mesh/armature datablocks (plus one shared constraint mesh).

## What v1.1.4 adds

### New: Bake to Frames (turn the simulation into exportable animation)

The simulation is written onto **bone keyframes** and the constraints on those bones that read
the proxies are **muted**; constraints evaluate after F-curves, so leaving them active would
override the keys. The motion is then driven purely by animation and plays and exports like any
other animation.

- Bake the point cache first: a live simulation is not reproducible between two separate runs,
  while a baked cache is.
- Sampling and writing (0-70% / 70-100%) are both chunked, so the interface stays responsive,
  the current frame advances, the sidebar shows progress and the job can be **stopped at any
  time**. Stopping withdraws what was already written and restores the muted constraints, so no
  half-finished result is left behind.
- Long bakes no longer stall: keys are written by rebuilding the fcurves in bulk (linear cost;
  measured 357k keys in ~2.5 s for 170 bones x 300 frames and 1.19M keys in ~8.3 s for x 1000
  frames), and each tick handles a single bone.
- **Delete Keyframes** removes exactly those channels and restores the constraints, so the whole
  operation is reversible.

### Baking and the time estimate

- The top of the panel gathers the cache status, **Bake / Delete Bake**, **Estimate (probe 5-10
  frames)**, the frame range, the two solver settings, and the **proxy/collider visibility
  toggles** plus **Reset Body Positions**.
- The **estimate** reports frames per second, total time and the finishing clock time, in the
  sidebar, the report line and the console.
- **Every bake frees the old cache first** (including each probe slice), so a bake always
  simulates from scratch and never reads stale results. This also fixed two problems: a bake
  that finished instantly after a delete, and an estimate that always read 0.
- **There is no frame-count limit**; above 300 frames a single duration notice appears.

### Collision layers

- The "Bone Chain Rigid Bodies" section offers a Blender-style **2 x 10** layer grid (multi-select,
  last layer by default).
- It decides **proxy-to-proxy** collisions only, and **colliders always cover the union of every
  layer the proxies use**, so they can never fail to block the chain.
- **Apply to Selected**: proxies take the selection **plus all their descendants** (selecting a
  chain root covers the whole chain), while **colliders only take the selected bones' own**. A
  warning appears when the chosen layers do not intersect the proxies' layers.

### Creation speed

- Initial-overlap separation now precomputes profiles, rejects early and evaluates once (about
  10x faster on that function).
- Adding colliders no longer evaluates the whole scene once per collider; measured on the same
  scene the median dropped from 3.075 s to 2.317 s, and chain creation from 6.078 s to 5.118 s.
- Applying collision layers and deleting colliders use indexes and multi-selection instead of
  scanning the whole scene per bone.

### Interaction and other fixes

- The sidebar is split into **collapsible sections**, matching MMD Tools' interaction.
- Fixed an error on Blender 5.2 where `WorkSpace.status_text_clear` does not exist (now uses
  `status_text_set(None)`).
- Background or window-less environments fall back to the synchronous bake.
- The load-time normalisation no longer overwrites collision layers you have set.

## Usage

### 1. Rigid-body cache bake

1. Select the armature and set **Start / End Frame** — the cache's own range, the same data
   Blender's own panel shows. Adjust **Substeps** and **Solver Iterations** if needed.
2. To learn the duration first, press **Estimate (probe 5-10 frames)**: it bakes 5-10 frames,
   measures the speed and writes "frames per second, total time, finishing clock time" into the
   sidebar (also the report line and the console). Changing the range asks for a fresh estimate.
3. Press **Bake**. It runs synchronously on the add-on's own main thread, so **following stays
   correct**; the price is an unresponsive interface, with **per-frame progress printed to the
   system console** (Window > Toggle System Console). Ranges above 300 frames get a duration
   notice first.
4. **Delete Bake** clears the result. Every bake frees the old cache first, so it always
   simulates from scratch.
5. Before baking you can inspect the proxies with **Show/Hide Proxies** and **Show/Hide
   Colliders**, and use **Reset Body Positions** to re-seat them on their bones and restore the
   follow state.

### 2. Bake to Frames

1. **Bake the cache first** — a frozen cache is what makes the result reproducible.
2. Press **Bake to Frames**: the progress bar and the current frame advance through both phases
   while the interface stays responsive.
3. Give up at any point with **Stop Bake to Frames**: it withdraws what was written and leaves no
   half result.
4. When it finishes, every baked bone carries keyframes and the proxy-reading constraints are
   muted, so the motion is pure animation and exports normally.
5. To hand the chain back to the physics, press **Delete Keyframes**: it removes those keys and
   un-mutes the constraints.

### 3. Collision layers

- A **2 x 10** grid; click a cell to tick or untick it (multi-select, last layer by default).
- It affects **proxy-to-proxy** collisions only; **colliders automatically cover every layer the
  proxies use**, so a collider can never fail to block the chain.
- New chains use the current selection; to change an existing chain, use the button in the next
  section.

### 4. Apply to Selected

- **Proxies**: the selected bones **and all their descendants** (selecting a chain root covers the
  whole chain).
- **Colliders**: only the colliders of the selected bones themselves.
- If the chosen layers do not intersect the proxies' layers the panel warns you, because the
  colliders would stop working.

### 5. Bone colliders

- **Add Colliders** creates passive colliders for the selected bones; a bone's existing collider
  is **replaced** first, so each bone keeps exactly one.
- Shape and radius come from the panel's **Collider Shape** and **Collider Radius** — change those
  before pressing to create a different kind.
- **Delete Selected Bone Colliders** accepts a multi-selection and removes them all at once.

### 6. Troubleshooting

- **The interface freezes while baking**: inherent to the synchronous bake. Watch the system
  console for per-frame progress, or use **Estimate** first to judge the duration.
- **Bake to Frames takes a while**: baking the point cache first makes it much faster; the writing
  phase handles one bone per tick and can be stopped at any time.
- **Undoing Bake to Frames**: use **Delete Keyframes**.

## Features

- Generate rigid-body proxies and spring joints for selected bone chains, including multiple chains at once.
- Add bone colliders so simulated chains can interact with the body, arms, legs, and other parts.
- Create IK from a continuous chain or bind a separate IK control bone to a solver chain in two-island mode.
- Reset physics proxies, create damped-follow constraints, toggle proxy visibility, and clean up generated content.
- Toggle limit-surface preview on armature-bound subdivision meshes and transfer local X-axis rotation for fingers and helper chains.

## Versions and installation

| Package | Minimum Blender version | Intended for |
| --- | --- | --- |
| `4.2` build | Blender 4.2 | Blender 4.2 and newer 4.x releases |
| `5.2` build | Blender 5.2 | Blender 5.2 and newer releases |

Both builds provide the same feature modules; their main difference is the Blender API compatibility target. Install only the build matching your Blender version. Do not mix files from the 4.2 and 5.2 builds.

1. Download the package for your Blender version from GitHub Releases.
2. Use the package marked **4.2** with Blender 4.2, or the **5.2** package with Blender 5.2.
3. Install a Blender 4.x extension from **Edit > Preferences > Extensions > Install from Disk**. Install a legacy add-on package from **Edit > Preferences > Add-ons > Install...**.
4. Enable the add-on and select an Armature. Press `N` in the 3D View and open the **Rigid Body Simulation** sidebar tab.

Creation tools for chains, colliders, IK, and rotation transfer require **Pose Mode**. The panel is also visible in Object and Edit modes for settings and management.

## 1. Rigid-body bone chains

Rigid-body chains are useful for hair, ribbons, skirts, and clothing that should follow character animation while retaining dynamic motion. The add-on creates a rigid-body proxy and physics joints for the selected bones; the root remains animation-driven.

### Create a single chain

1. In Pose Mode, select a continuous parent-child chain.
2. Make the root the active bone. The root itself does not receive a dynamic body.
3. Choose a preset or adjust body radius, length scale, mass, damping, root-follow strength, and spring settings.
4. Click **Create Rigid-Body Chain** and play the timeline to inspect the simulation.

The images show selecting one chain, creating its proxies, and the resulting simulation.

| Select a chain | Create a rigid-body chain |
| --- | --- |
| ![Select one chain](images/选中单个链条.jpg) | ![Create a chain](images/选中单个链条创建刚体链.jpg) |

![Simulation of all rigid-body chains](images/所有刚体链的模拟效果.gif)

### Multiple chains and batch skirt setup

The original workflow using an active root and one continuous chain is preserved. The add-on can also identify multiple chains from the current selection:

- Select the roots of multiple chains to build them in one operation.
- When selected bones belong to separate chain islands, the add-on finds each chain root and builds the chains independently.
- For segmented skirt rigs, select all chain roots and create proxies and joints for each chain in one operation.

![Select bones from separate chain islands](images/选择任意孤岛链条的任意一根骨骼.jpg)

![Build rigid-body chains from multiple islands](images/选择任意孤岛链条的任意一根骨骼创建对应的刚体链.jpg)

![Select all skirt chain roots](images/选择裙摆刚体链所有根骨骼.jpg)

![Batch-create skirt chains](images/批量创建裙摆刚体骨骼链.jpg)

### Presets and parameters

The panel provides four built-in presets: **Default, Skirt, Hair, and Ribbon**. Values can be adjusted after choosing a preset. Enter a name and click **Add** to save the current settings to the scene. Select a user preset to delete it; leaving the name field empty saves changes to the current preset.

#### Hair

The Hair preset starts with a larger proxy radius and mass for longer strands. Increase damping gradually if the strand keeps oscillating or jitters during fast motion.

#### Ribbon

The Ribbon preset uses a smaller radius and mass with softer springs for narrow, elongated structures. Increase spring damping or reduce mass if it rebounds too much.

#### Skirt

The Skirt preset offers moderate mass and stable root following, making it suitable for batch creation across multiple skirt chains. Tune proxy radius and length scale for the number of layers and spacing between chains.

| Preset | Radius | Length scale | Mass | Linear damping | Angular damping | Root follow | Spring stiffness | Spring damping |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Default | 0.01 | 0.85 | 0.50 | 0.85 | 0.45 | 0.50 | 10 | 7.5 |
| Skirt | 0.01 | 0.85 | 0.50 | 0.85 | 0.45 | 0.50 | 10 | 7.5 |
| Hair | 0.02 | 0.80 | 1.50 | 0.95 | 0.55 | 0.50 | 15 | 10 |
| Ribbon | 0.005 | 0.85 | 0.25 | 0.75 | 0.65 | 0.50 | 7.5 | 5 |

Radius and length scale set proxy coverage; mass controls inertia; linear and angular damping suppress motion. Root-follow strength and spring settings affect how the chain follows, rebounds, and settles. Spring stiffness and damping use a `1–100` panel scale and are converted to internal values when joints are created.

### Follow, reset, and baked preview

- **Damped Follow** creates or overrides a follow constraint for each selected bone. Its target proxy is found from the first child bone; bones without a matching child proxy are skipped.
- **Reset Body Positions** moves all generated rigid-body proxies for the active armature back to their corresponding bone centers while preserving chain joints and root-follow relationships.
- **Optimize Baked Preview** toggles the subdivision modifiers' **Use Limit Surface** option on meshes bound to the armature. It helps compare baked simulation previews; it does not clear or rebake the rigid-body cache.
- **Rotate bones during playback** to move upstream bones; the chain is updated from its anchor and continues simulating.

If an old cache leaves a proxy at an outdated position, inspect the rigid-body world cache and clear or rebake it. Use **Reset Body Positions** afterward if the proxies need realignment.

![Proxy left in place by an old cache](images/旧缓存导致的刚体代理停留.jpg)

| Reset body positions | Follow root motion after reset |
| --- | --- |
| ![Reset body positions](images/重置刚体位置功能.jpg) | ![Follow root motion after reset](images/重置刚体后即可跟随根骨骼移动和旋转.gif) |

| Rotate a bone during simulation | Damped follow auto-target |
| --- | --- |
| ![Rotate bones during simulation](images/模拟时的骨骼旋转操作.gif) | ![Create damped follow](images/创建阻尼跟随并自动指定目标代理.gif) |

| Unoptimized baked preview | Optimized baked preview |
| --- | --- |
| ![Unoptimized baked preview](images/未优化烘焙预览效果.gif) | ![Optimized baked preview](images/优化烘焙预览效果.gif) |

The rigid-body world's **Steps Per Frame** and **Solver Iterations** affect collision precision and performance. Higher values can improve stability for fast-moving bodies or small colliders, but increase simulation cost. Start low and increase them gradually.

![Adjust rigid-body steps and solver iterations](images/调整刚体每帧步数以及迭代次数.jpg)

## 2. Bone colliders

Bone colliders are passive obstacles driven by bones. Use them on the torso, arms, legs, or other body parts to interact with simulated hair and clothing. Select one or more bones, set the radius, choose **Box**, **Capsule**, or **Sphere**, and click **Add Colliders**. Adding a collider again for the same bone replaces that add-on collider.

Rigid-body proxies generated for chains and bone colliders use Blender's **last collision collection (collection 20, index 19)**. MMDTools/PMX rigid bodies use the first 16 collision groups, so they are assigned to separate layers and RBS bodies do not collide with MMDTools bodies by default.

| Add bone colliders | Collision result |
| --- | --- |
| ![Create bone colliders](images/创建骨骼碰撞体.gif) | ![Rigid-body and bone-collider interaction](images/刚体链与骨骼碰撞体的碰撞交互效果.jpg) |

**Show/Hide** changes viewport and render visibility only. Hidden colliders remain active in physics. Use **Delete Selected Bone Colliders** to remove colliders from selected bones, or use the delete-all controls to remove all generated colliders on the armature.

![Toggle bone-chain and collider visibility](images/骨骼链和骨骼碰撞体的显示与隐藏.gif)

![Delete generated content by module](images/删除对应模块的所有内容.gif)

## 3. IK binding

The add-on creates Blender-native IK constraints and a movable custom control shape. **IK Custom Object Scale** applies one value uniformly to the X, Y, and Z axes.

### Continuous-chain mode

Select a continuous IK chain and make its end bone active, then click **Create IK Bone Chain**. The add-on creates an IK control bone and control shape, then adds an IK constraint to the solver chain.

### Two-island mode

To bind an existing, separate IK control bone:

1. Select the existing IK control bone and make it active. This island must contain exactly one bone.
2. Also select the separate, continuous, unbranched chain to solve.
3. Click **Create IK Bone Chain**.

The active bone is reused as the IK target, so no additional control bone is created. The terminal bone of the other island receives the IK constraint, and the chain length is based on the selected solver bones. Selections with more than two islands, multiple bones in the control island, or a branched solver chain are rejected.

![Create an IK bone chain](images/IK骨骼链的创建.gif)

Use **Delete Selected Bone IK** from a related control or IK bone to remove its generated binding. **Delete All IK Bones** removes the add-on's IK content from the armature.

## 4. Rotation transfer

Rotation transfer is useful for fingers and helper bones that should inherit a parent's local X-axis rotation. Select a continuous chain, make the source bone active, and click **Add**. The add-on adds local-space `Copy Rotation` constraints to following bones, using only the X axis. Repeating the operation replaces only the add-on's transfer constraints and leaves other custom constraints intact.

**Delete** removes rotation-transfer constraints from selected bones. **Delete All Rotation Transfer** clears the add-on's rotation-transfer constraints from the armature.

![Finger rotation transfer](images/手指的旋转传递效果.gif)

## Visibility, deletion, and tips

- **Show/Hide Proxies** changes visibility for rigid-body proxies on the active armature only; physics continues running. Collider visibility behaves the same way.
- **Delete Selected Bone Bodies** removes generated proxies and joints associated with selected bones. The delete-all controls clear rigid-body chains, colliders, IK, or rotation transfer by module.
- Cleanup controls remove generated content from the selected module independently, keeping unrelated module content separate.
- Keep chain selections unambiguous. Single-chain mode expects a continuous parent-child chain; multi-chain mode identifies chains from their selected roots or child bones.
- If chains penetrate or jitter, check collider radius, proxy length, mass, and damping. Thin structures may need a smaller radius and adjusted spring settings.
- If proxies are displaced or the cache is stale, inspect the cache first; clear or rebake it, then reset proxy positions as needed.
- Results depend on armature hierarchy, scene scale, rigid-body world settings, and cache state. Test settings on a short chain before applying them to a complete character.

This add-on uses Blender's built-in rigid-body system and is licensed under **GPL-3.0-or-later**.
