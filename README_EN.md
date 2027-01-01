# Rigid Body Simulation

**Blender 5.2.x · v2.0.7** · [Download the extension ZIP](https://github.com/ayacyann/RigidBodySimulation/releases/download/v2.0.7/RigidBodySimulation-2.0.7-Blender5.2-extension.zip) · [Video tutorial on Bilibili (Chinese)](https://www.bilibili.com/video/BV1v62qzYEnh) · [Release notes](https://github.com/ayacyann/RigidBodySimulation/releases/tag/v2.0.7) · [简体中文](README.md)

Give long hair time to settle after a step and keep skirt panels together during a turn. Preview your rig with XPBD on the GPU or Bullet on the CPU, then bake each shot to editable bone keyframes.

![The same side step with the physics drivers muted on the left and XPBD driving the hair and skirt on the right](images/tutorial-2.0.7/physics-preview.gif)

*[Tutorial, 05:40](https://www.bilibili.com/video/BV1v62qzYEnh?t=340). Watch the ends of the hair and the hem as the character shifts weight and stops. Physics is muted on the left and enabled on the right.*

## Install and start

1. Download **[RigidBodySimulation-2.0.7-Blender5.2-extension.zip](https://github.com/ayacyann/RigidBodySimulation/releases/download/v2.0.7/RigidBodySimulation-2.0.7-Blender5.2-extension.zip)**. Keep it zipped. GitHub's automatic **Source code** archives are for development.
2. In Blender 5.2, open **Edit → Preferences → Add-ons → top-right menu → Install from Disk**. Select the ZIP and enable **Rigid Body Simulation**. When upgrading, keep only one copy enabled and restart Blender.
3. Select the armature, press `N` in the 3D Viewport and open the **刚体模拟** sidebar tab. Enter **Pose Mode** to create chains, colliders and auxiliary constraints.

If the rig already has chains, [start with a preview](#preview). For a new character, try one strand of hair first. Check that it follows the head and slides over the shoulder before building the remaining chains.

### Tutorial chapters

Click a timestamp to watch that part of the tutorial on Bilibili, or a chapter title to read the instructions below.

| Video time | Chapter | What to check |
| --- | --- | --- |
| [00:00](https://www.bilibili.com/video/BV1v62qzYEnh) | [Inspect the rig and build chains](#setup) | Missing or duplicate physics objects |
| [01:18](https://www.bilibili.com/video/BV1v62qzYEnh?t=78) | [GPU and CPU preview](#preview) | Live dragging, playback and gravity |
| [03:44](https://www.bilibili.com/video/BV1v62qzYEnh?t=224) | [Bone distance limits](#distance) | Gaps, compression and flared tips |
| [05:52](https://www.bilibili.com/video/BV1v62qzYEnh?t=352) | [Preroll and segment baking](#bake) | Redoing one shot without changing the others |
| [07:51](https://www.bilibili.com/video/BV1v62qzYEnh?t=471) | [Tuning, presets and collision layers](#tuning) | Firm roots, lighter tips and reusable settings |
| [09:20](https://www.bilibili.com/video/BV1v62qzYEnh?t=560) | [Workflow and troubleshooting](#help) | Checks before writing the final keys |

<a name="setup"></a>

## Inspect the rig and build chains

The header counts physics objects on the active armature. The tutorial rig has **27 chains, 107 proxies, 107 joints, 9 colliders and 84 distance pairs**. Compare the counts before and after a batch operation. Your rig will have its own totals.

1. **Select the chain.** Select a continuous parent–child chain and make its root active. The root anchors the chain. Its children receive dynamic bodies. For a skirt, select several chain roots at once. The extension can also find the roots of separate selected bone islands.
2. **Build.** In **Rigid-Body Bone Chain**, choose a preset such as **Long Hair (Natural Drape)** or **Skirt (Single / Pleated)** and click **Create Chain**. Show the proxies to check their alignment.
3. **Add contact surfaces.** Select body bones such as the head, shoulders or thighs. In **Bone Colliders**, choose the shape and radius and click **Add**. Adding a collider to the same bone replaces its previous one. Preview a turn or a step to check contact.
4. **Compare.** Read the status line to see which solver, cache or keys are driving the rig. **Mute / Unmute** temporarily switches the physics constraints. **Proxies**, **Colliders** and **Lines** control display only. Hidden proxies still simulate.

<details>
<summary>Illustrated examples · one chain, a skirt and body colliders</summary>

| Selection | Result |
| --- | --- |
| ![Select a connected chain](images/选中单个链条.jpg) | ![Bodies on the child bones](images/选中单个链条创建刚体链.jpg) |
| ![Select members of separate chains](images/选择任意孤岛链条的任意一根骨骼.jpg) | ![Build multiple independent chains](images/选择任意孤岛链条的任意一根骨骼创建对应的刚体链.jpg) |
| ![Select all skirt roots](images/选择裙摆刚体链所有根骨骼.jpg) | ![Build skirt chains in one pass](images/批量创建裙摆刚体骨骼链.jpg) |
| ![Add bone colliders](images/创建骨骼碰撞体.gif) | ![Inspect body contact](images/刚体链与骨骼碰撞体的碰撞交互效果.jpg) |

</details>

<a name="preview"></a>

## GPU and CPU preview

Both solvers use the same chains. **An existing cache keeps playing after a solver switch.** To simulate with new settings, write any result you want to keep, then click **Delete Cache**.

### XPBD GPU

Park the playhead at the pose you want to start from. Switch to **XPBD (GPU)** and click **Start GPU** if needed. The solver starts at the current pose with zero initial velocity and pauses Bullet. To test follow-through, enable **Live Drag**, pause the timeline, move the character from side to side and watch how long the tips keep moving.

| Quality preset | When to use it |
| --- | --- |
| Performance · 6 substeps | Check the overall motion in a crowded scene |
| Balanced · 10 substeps | Default for everyday tuning |
| Accuracy · 16 substeps × 2 iterations | Inspect a jump, fast turn or difficult contact |
| Custom | Set substeps, iterations and joint velocity damping separately |

![Tutorial 01:52, XPBD quality presets and preview modes](images/tutorial-2.0.7/gpu-presets.jpg)

- **Live armature** drives the deforming mesh. **GPU overlay only** draws proxy lines for a quick motion check. **Smoothing** starts at `0.15`. Increase it slightly for jitter, then check for excessive lag.
- **Auto-Hide** hides static Bullet proxies. **1-Pass** is enabled by default to reduce repeated work during playback.
- **Body Col** controls contacts between different dynamic chains. Switch it off if hair strands push each other around. Head and shoulder colliders on shared layers still work.
- **Subsurf** toggles the limit surface setting on bound meshes. **Apply Mods** applies eligible non-skinning modifiers to the mesh. Save a copy before applying modifiers, particularly on meshes with shape keys.

### Bullet CPU

Switch to **Bullet (CPU)** and check that the rigid-body world is enabled. The initial settings are **20 substeps per frame and 20 solver iterations**. **Natural drape (CPU)** softens angular springs and damping on generated joints. Disable it before baking if you prefer the original stiffness. Linear springs and XPBD settings are unchanged.

**Start live playback at the bake start frame.** Jumping over frames that Bullet has yet to simulate can leave the chains stationary. Live preview temporarily plays every frame and restores the previous sync mode on stop. Bake a cache before scrubbing freely.

### What Reset changes

For both solvers, **Reset** clears local location and rotation and sets scale to 1 on **all chain roots and their children** on the active armature. It then aligns bodies, anchors and joints to the bones. Other bones, animation keys and the base motion are preserved. Deal with an existing cache first. If keys are still driving the chains, [choose the appropriate cleanup operation](#cleanup).

<a name="distance"></a>

## Bone distance limits

Adjacent skirt panels can separate during a turn or fold into each other when the legs come together. Under **Rigid-Body Bone Chain → Bone Distance Limits**, pair the chains to limit both stretching and compression.

1. In Pose Mode, select roots or members of at least two chains. Choose a **Match** mode.
2. Set the multipliers. Leave **Limit Tips** enabled for most hair and skirt setups. Click **Add / Update**, then enable **Lines**.
3. Preview a turn and a side step. Filter the list with **Selected** and click a row to select both bones. Click **Add / Update** again after editing the settings.

| Match mode | Best use |
| --- | --- |
| Nearest in 3D, matching numbers | Default. Pair corresponding links on nearby chains. Start with `K = 2` for a single skirt ring. For staggered layers, try `3–4` and enable **Layered** |
| Chain number | The roots have a clear numbering order and matching child numbers. Enable **Loop** to close a ring |
| Chain order | The names differ but the bones appear in the same order along the chain. Also supports **Loop** |
| Selected pair | Select exactly two bones to fix a local gap |

**Multipliers use the initial distance.** If two bones start 10 cm apart, a minimum of `0.50` and a maximum of `1.20` give them a 5–12 cm range. The tutorial suggests starting with a maximum of `1.15–1.30`. Set the minimum to `0` to allow full compression. Individual presets can supply different values. **Limit Tips** also constrains the ends so they are less likely to flare into a V.

![Tutorial 05:11, the skirt shows amber, coral and cyan distance lines](images/tutorial-2.0.7/distance-limits.jpg)

| Line | Meaning | What to check if it persists |
| --- | --- | --- |
| 🟠 Amber | Within the range | Judge the silhouette and follow-through |
| 🔴 Coral | Beyond the maximum | Check for a distant or incorrect partner before allowing more stretch |
| 🔵 Cyan | Below the minimum | Check for unwanted cross-layer links or a high compression floor |

<a name="bake"></a>

## Preroll and segment baking

Use the **cache** to review motion and **keyframes** to edit or export it. A scene has one shared cache. Write each shot to keys before moving on so its motion survives cache replacement.

### Start with one shot

1. Open **Bake & Keyframes** and set **Start / End**. **Sync** copies the timeline range into the panel.
2. **Preroll** defaults to `0`. If the first frame pops, try the tutorial's **20–24 frames**. XPBD holds the opening pose while settling. Bullet reserves earlier cache frames. Preroll only affects simulation, so leave the output start unchanged.
3. For a long shot, try **Estimate**. It measures a short sample of about 5–10 frames and clears the probe cache. Click **Bake Cache**, then scrub through the opening, turn and stop. This step creates no bone keys.
4. Expand **Keyframe Options**. A useful first pass is **All Chains**, **Frame Step 1** and **New Action** to keep the original. Click **Bake Keys** after reviewing. For repeat work, **Bake Cache & Keys** combines both operations.

| Scope | Bones written |
| --- | --- |
| Active Armature | Dynamic proxy bones and other bones driven by the extension on this rig. A GPU bake is limited to the bones in its cache |
| All Chains | Roots and children of all rigid-body chains on the active armature. Ordinary body motion outside the chains is preserved |
| Selected Chains | Select one member per chain to include the entire chain. Multiple chains are supported |

**Rot Only** skips location channels and leaves existing location keys in place. **Frame Step 1** writes every frame. Writes replace existing keys on the targeted channels inside the segment. Select **New Action** on the first segment to work on a copy. Further segments use **Same Action** and the same slot.

### Example with two consecutive shots

| Shot | Start–End | Preroll | Keys at step 1 |
| --- | --- | --- | --- |
| First | 0–288 | 24 frames | Frames 0–288, 289 samples |
| Second | 289–653 | 24 frames | Frames 289–653, 365 samples |

After writing the first shot, choose **Next** or enter the second range. Both endpoints are inclusive, so starting the next shot at 288 would overlap. The second shot settles independently. **Its preroll never writes into the first shot.** To redo the second shot, place the playhead inside it, click **At Frame** and check the range before removing any keys.

![Tutorial 06:36, the timeline distinguishes the written, current and pending shots](images/tutorial-2.0.7/segment-bake.jpg)

- **Camera cuts** come from timeline markers bound to different cameras in the current scene. Ordinary markers do not split the shot. With no cuts or valid writes, the current bake range is one segment.
- **Manual ranges** retain their actual written boundaries. With no camera cuts, **Next** can propose another segment of the same length after a write. Adjust the end frame as needed. Written ranges take precedence over proposed camera segments.
- **Before switching**, write or delete an unwritten cache. Automatic replacement requires an already written cache exclusive to this rig. Check shared worlds containing other rigs or dynamic objects manually.
- Choose a solver, preroll and sampling step for each shot. Stopping a write rolls back the incomplete operation and preserves completed segments.

<a name="cleanup"></a>

### Choose a cleanup operation

| Goal | Button | Effect |
| --- | --- | --- |
| Recalculate the simulation | **Delete Cache** | Releases the shared cache and keeps written keys |
| Undo the recorded write for one entire segment | **Delete Segment Keys** | Uses the active rig's write records. Keeps the cache and other segments. Removing the last segment can restore the source Action |
| Clear a few chains, including manual animation | **Delete Chain Keys in Segment…** | Uses the separate **Delete Scope** above it. Removes location and rotation from the targeted roots and children, then restores their physics drivers |
| Remove baked chain motion and resume simulation | **Clear Baked Chain Keys and Resume Physics** | Removes recorded chain keys and qualifying near-zero location keys, releases the matching exclusive cache and restores the drivers |
| Inspect residual location curves only | **Clean Position Keys Only…** | Available in **Keyframe Options** when there are no write records. Review the count before confirming |

> **Check for manual keys first.** The segment's **Delete Scope** defaults to **Selected Chains**. **All Chains** stays on the active armature. Even with no bake records, **Delete Chain Keys in Segment…** removes every location and rotation key within the inclusive range on those chains, including keys on locked or muted curves. It preserves ordinary bones, other chains, scale, custom properties and out-of-range keys. Check the frame range, chain count and key count before confirming.

When you clear only a subset of chains, remaining records can still block a full overwrite of the segment. Resolve those records before rebaking the entire shot. Once the physics drivers are active, **Reset** and preview from the first frame.

<details>
<summary>Older projects, residual key detection and Action safety</summary>

- Residual location detection requires all XYZ channels to cover every frame for at least three frames, with absolute values at most `0.00001` and linear interpolation. The last key may be constant. Muted curves are checked. Locked, modified, incomplete or visibly moving curves are preserved. Manual keys with the same signature can qualify.
- With **New Action**, cleanup continues on a copy when the source still has matching residual location keys. If several objects share one slot, make the Action independent first.
- If an extracted character's baked Action was deleted, loading the file moves stale records and the associated written XPBD cache to a backup. When the original Action still exists but the binding changed, switch back to the requested Action and slot.
- For channels without later source keys, the extension preserves the previous tail pose over the applicable interval. Later manual keys restore normal evaluation. With the extension disabled or only curves exported, Blender's own extrapolation applies.

</details>

<a name="tuning"></a>

## Tuning, presets and collision layers

### Tune one chain, then reuse the settings

The 10 built-in presets cover Default, Long Hair, Bangs / Short Hair, Single / Pleated Skirt, Multi-Layer Dress, Ribbon / Sash, Cape / Wide Sleeve, Tail / Animal Ears, Pendant / Metal Charm and Soft Elastic.

1. Select a representative chain and click **Pick**. Watch a turn, then see how long the tips sway after a sudden stop. **Apply** updates the selected chains in place.
2. To copy a setup, save a custom preset, select the target chains, reselect the preset and click **Apply**. A `-` indicates mixed values. Leave that field alone to preserve the existing differences.
3. Under **Manage & JSON I/O**, use **Export** and **Import** to share custom presets between projects. Import replaces presets with matching names, so export your current set first.

| Desired motion | What to try |
| --- | --- |
| Soft hair or fabric with longer follow-through | Reduce stiffness and damping, then allow more swing. For gravity-driven hair, try an angular spring multiplier close to zero |
| Short hair or heavier fabric that stops quickly | Increase stiffness and damping and narrow the swing limit. Recheck contact during turns |
| Firm roots with light tips | Under **Root-to-Tip Taper**, try tip mass and stiffness multipliers of `0.6–0.8` and tip swing of `1.2–1.4`. A multiplier of `1` keeps the root value |
| Twisting or unstable motion | Under **Angle Limits**, constrain swing on X/Z and twist on Y. Twist is capped at 85°. Enable **Hard Pose Clamp** if needed |

![Tutorial 08:50, soft and firm settings during the same turn](images/tutorial-2.0.7/tuning.jpg)

### Keep hair off the shoulders without pushing the skirt

**Collision Layers** offers 20 layers in two rows. Select the hair roots, choose layer 1 and click **Apply**. Put the skirt chains on layer 2. Assign head and shoulder colliders to layer 1, thighs to layer 2, and any body collider that should affect both groups to both layers.

- For proxies, **Apply** affects selected bones and their descendants. For colliders, it affects only the selected bones.
- New colliders use the union of the rig's chain layers until manually assigned. Check for at least one shared layer when contact is missing.
- In XPBD, **Body Col** enables contacts between different chains on shared layers. It skips same-chain, same-bone, collision-disabled joint pairs and distance-linked pairs. Ordinary bones, anchors and native scene bodies do not act as XPBD bone colliders.

<details>
<summary>Auxiliary constraints, batch cleanup and Unity export</summary>

- **Damped Follow** uses the first child's proxy as its target. Bones without a matching proxy are skipped. [Example](images/创建阻尼跟随并自动指定目标代理.gif)
- **IK Bone Chain** uses a connected selection with the tip active. To reuse an existing control, make it the active one-bone island and select a separate continuous, unbranched chain. [Example](images/IK骨骼链的创建.gif)
- **Rotation Transfer** propagates local X rotation along a selected child chain. Make the source active, then click **Add**. [Finger example](images/手指的旋转传递效果.gif)
- **Batch cleanup** removes generated objects by module. To revise animation on a shot, use the bake panel's key removal controls to keep chains and colliders intact.
- **Unity GPU Bridge** exports extension physics objects by default. Upper and lower distance bounds and tip limits can be written to `.rbsb`. After updating both ends, re-export or run a full Live Link sync. Enable **Enable Self Collision** in Unity for same-layer contacts between different chains.

</details>

<a name="help"></a>

## Workflow and troubleshooting

**Test the swing → inspect the lines → write each shot.** Use Live Drag to judge how the rig settles, play a turn to check skirt spacing and then set preroll, estimate the cost, review the cache and write the keys.

| Symptom | What to try |
| --- | --- |
| GPU lines move but the mesh stays still | Switch from overlay-only preview to live armature drive. Check whether the rig is muted, cached or key-driven |
| No visible drape on CPU | Enable the rigid-body world, unmute physics and check **Natural drape (CPU)**. Delete an empty cache and play from the bake start |
| A pop on the first frame or a wrong pose after a cut | Check the range and bound Action. Reset the chains and add preroll. Check the deletion scope before removing keys |
| **Bake Keys** is disabled | Select the correct rig. Check that its cache is playing, the panel range matches the cache exactly and the segment has no existing write |
| A character extracted into a new scene shows one segment | Expected without camera cuts or valid writes. Enter the range you need |
| An outdated panel or a `cookie doesn't exist` installation error | Check for duplicate installations. Save your work, restart Blender and check that its temporary directory exists and is writable |

## Development and license

With Python 3.11 or later, run these commands from the repository root. The release script builds only the Blender 5.2 extension. Tutorial media, development tools and tests stay outside the install archive.

```sh
python tests/test_math_and_packaging.py
python scripts/build_release.py --verify
```

The extension code is licensed under [GPL-3.0-or-later](LICENSE). The comparison clip and screenshots are excerpts from the v2.0.7 tutorial, produced with the Blender 无限之心 extension by Bilibili creator 只剩一瓶辣椒酱.
