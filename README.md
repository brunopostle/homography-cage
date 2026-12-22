# Homography Cage

A Blender extension that applies a true 3D **homography** (projective transform) to
a mesh, authored by dragging the corners of a cuboid cage.

![Homography Cage warping a mesh, with the cage gizmos and matrix panel visible](screenshot.jpg)

It's the 3D generalisation of the 2D "corner-pin" / perspective-quad tools found in
compositing and image editors (e.g. GIMP's Perspective transform tool, or Blender's
own compositor `Corner Pin` node) — the same mathematical object (a projective
transform), just working on a cuboid of 8 points in 3D instead of a quad of 4 points
in 2D.

## Why not just use a Taper?

Blender's built-in Taper / Simple Deform is *not* a projective transform — it's a
per-axis scale driven by position along another axis. A homography is different, and
strictly stronger:

* **Straight lines stay straight.** Every line in the source maps to a line in the
  result (a Taper bends them).
* **Planes stay planar.** Every flat face stays flat.
* **Developable surfaces stay developable.** Because it's a plane-to-plane,
  line-to-line map, a surface that unrolls flat before the transform (a cylinder, a
  cone, a sheet-metal part, an architectural facade) still unrolls flat afterwards.
  A Taper does not preserve this property.
* You still get a genuine perspective/vanishing-point effect — parallel edges of the
  source converge — which is the visual point of doing this at all.

## Interaction

Corners of the cage are pinned in **exact 5-point groups**: grab any one corner
(gizmo dot, or select + <kbd>G</kbd>) and move it. Its three edge-neighbours and its
diagonal antipode stay put. Those 5 constrained points determine a unique 3D
homography; the remaining 3 corners are solved so all six faces stay planar. Every
drag is an exact projective cuboid — there's no best-fit. A corner can't be dragged
through the plane of three held corners, as that would send part of the cage through
infinity: it stops at the last valid position.

Two ways to move a corner:

* drag its gizmo dot — free translation parallel to the view plane
* select it, press <kbd>G</kbd> — Blender's native grab (X/Y/Z + numeric entry)

Both re-solve the homography live.

## Output

* A live per-vertex preview of the target mesh, with its modifier stack applied.
  (Blender object transforms are affine and can't represent a homography, so the
  preview is a real, separately-built mesh using the perspective w-divide.)
* **Bake** writes the warped result to a new, independent mesh object.
* The current 4x4 matrix is shown in the panel; **Copy Matrix** copies it to the
  clipboard as a Python nested list. **Paste Matrix** sets the cage from a 4x4 on the
  clipboard, to repeat a transform on another mesh or in another file: build a cage
  there first. It reads any 16 numbers in row order (a Python list, a NumPy array, a
  Blender `Matrix`). The matrix is in world coordinates.

## Install

This is a Blender **extension** (the packaging format introduced in Blender 4.2,
using `blender_manifest.toml`), not a legacy `bl_info`-style add-on.

1. Download or clone this repository.
2. Zip the folder so `blender_manifest.toml` sits at the top level of the zip.
3. Either drag-and-drop the zip onto a Blender window, or use
   **Edit > Preferences > Get Extensions > (dropdown menu) > Install from Disk**,
   and pick the zip.

Alternatively, for a one-off session, open `__init__.py` in Blender's Text Editor
and click **Run Script** — no install required, but it won't persist across restarts
and won't appear in the Extensions list.

Requires Blender 4.2+ and NumPy (bundled with Blender's Python).

## Use

1. Select a mesh object (optional — used as the transform target and to size the
   initial cage), then **View3D > Sidebar (N) > Homography tab > Build Cage**. A flat
   mesh gets a cage with a depth of a tenth of its size, centred on the mesh.
2. Drag a corner to shape the perspective. The panel shows a live preview and the
   resulting matrix.
3. **Bake** to commit the warp to a new mesh, or **Reset** to return to identity.

## Releasing

Set `version` in `blender_manifest.toml`, add a section for it to `CHANGELOG.md`, commit,
then push a tag `vX.Y.Z` of the same version. GitHub Actions builds the zip, checks it
with Blender's validator and publishes the release.

## License

Bruno Postle <bruno@postle.net> July 2026

GPL-3.0-or-later. See [LICENSE](LICENSE).
