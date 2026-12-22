# SPDX-License-Identifier: GPL-3.0-or-later
#
# Homography Cage, a Blender extension for 3D perspective (homography) transforms.
# Copyright (C) 2026 Bruno Postle
#
# This program is free software: you can redistribute it and/or modify it
# under the terms of the GNU General Public License as published by the Free
# Software Foundation, either version 3 of the License, or (at your option)
# any later version. See the LICENSE file distributed with this program, or
# <https://www.gnu.org/licenses/>.
"""
Homography Cage — author a 3D projective (homography) transform by dragging the
corners of a cuboid. The 3D analogue of a 2D perspective ("corner-pin") tool.

INTERACTION (exact, 5-point)
    Grab any corner and move it. Its three edge-neighbours and its antipode
    (the diagonally opposite corner) stay put. Those 5 constrained corners
    determine a unique 3D homography, and the remaining 3 corners are moved to
    the positions that keep all six faces planar. Every drag is an exact
    projective cuboid — no best-fit. A corner stops where going further would
    send part of the cage through infinity.

    Two ways to move a corner:
      * drag its gizmo dot   -> free translation parallel to the view plane
      * select it, press G   -> Blender's native grab (X/Y/Z + numeric entry)
    Both re-solve the homography live.

OUTPUT
    * Live per-vertex preview on a target mesh, with the target's modifier stack
      applied (Blender object transforms are affine and cannot represent a
      homography, so the preview is a real transformed mesh built with the
      perspective w-divide).
    * "Bake" writes the warped result to a new, independent mesh object.
    * The 4x4 is shown in the panel; "Copy Matrix" yields a Python list,
      and "Paste Matrix" sets the cage from one.

INSTALL   Zip this folder (blender_manifest.toml at the top level of the zip),
          then either drag-and-drop the zip onto a Blender window, or use
          Edit > Preferences > Get Extensions > (dropdown) > Install from Disk.
USE       View3D > Sidebar (N) > "Homography" tab > Build Cage, then drag corners.
"""

import re

import bpy
import numpy as np
from bpy.app.handlers import persistent
from bpy.props import BoolProperty, FloatVectorProperty, IntProperty, PointerProperty
from bpy.types import GizmoGroup, Operator, Panel, PropertyGroup
from bpy_extras import view3d_utils
from mathutils import Matrix

# ---------------------------------------------------------------------------
COLL_NAME, CAGE_NAME = "Homography", "Homography_Cage"
WIRE_NAME, PREVIEW_NAME, RESULT_NAME = (
    "Homography_Wire",
    "Homography_Preview",
    "Homography_Result",
)
CORNER_PREFIX, SRC_KEY = "HCorner_", "homography_src"
MATRIX_KEY, CORNERS_KEY = "homography_matrix", "homography_corners"

_updating = False  # re-entrancy guard for the depsgraph handler


def corner_order():
    return [(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)]


def box_edges():
    return [
        (i, j) for i in range(8) for j in range(i + 1, 8) if bin(i ^ j).count("1") == 1
    ]


def get_collection():
    c = bpy.data.collections.get(COLL_NAME)
    if c is None:
        c = bpy.data.collections.new(COLL_NAME)
        bpy.context.scene.collection.children.link(c)
    return c


def corner_empties(scene):
    out = []
    for i in range(8):
        o = scene.objects.get(f"{CORNER_PREFIX}{i}")
        if o is None:
            return []
        out.append(o)
    return out


# ---------------------------------------------------------------------------
# maths: normalised 3D DLT (verified) + perspective apply
# ---------------------------------------------------------------------------


def solve_homography_3d(src, dst):
    src, dst = np.asarray(src, float), np.asarray(dst, float)

    def nm(P):
        c = P.mean(0)
        d = np.linalg.norm(P - c, axis=1).mean()
        s = np.sqrt(3.0) / d if d > 1e-12 else 1.0
        return np.array(
            [
                [s, 0, 0, -s * c[0]],
                [0, s, 0, -s * c[1]],
                [0, 0, s, -s * c[2]],
                [0, 0, 0, 1.0],
            ]
        )

    def ap(T, P):
        Q = (T @ np.c_[P, np.ones(len(P))].T).T
        return Q[:, :3] / Q[:, 3:4]

    Ts, Td = nm(src), nm(dst)
    sN, dN = ap(Ts, src), ap(Td, dst)
    A = []
    for (x, y, z), (xp, yp, zp) in zip(sN, dN):
        A += [
            [x, y, z, 1, 0, 0, 0, 0, 0, 0, 0, 0, -xp * x, -xp * y, -xp * z, -xp],
            [0, 0, 0, 0, x, y, z, 1, 0, 0, 0, 0, -yp * x, -yp * y, -yp * z, -yp],
            [0, 0, 0, 0, 0, 0, 0, 0, x, y, z, 1, -zp * x, -zp * y, -zp * z, -zp],
        ]
    _, _, Vt = np.linalg.svd(np.asarray(A))
    H = np.linalg.inv(Td) @ Vt[-1].reshape(4, 4) @ Ts
    m = np.max(np.abs(H))
    return H / m if m > 1e-12 else H


def apply_H(H, P):
    Q = (H @ np.c_[P, np.ones(len(P))].T).T
    w = Q[:, 3:4]
    w = np.where(np.abs(w) < 1e-9, np.sign(w) * 1e-9 + 1e-12, w)
    return Q[:, :3] / w


def horizon_clear(H, P):
    """Whether every point of P is on the same side of H's horizon.

    The horizon is the plane that H sends to infinity (w = 0). A cage that
    reaches it is infinitely large, and one that crosses it is torn in two, with
    its far part flipped to the other side.
    """
    w = np.c_[P, np.ones(len(P))] @ H[3]
    w = w * np.sign(w.sum())
    return bool(w.min() > 1e-3 * w.max())


def matrix_problem(H, src):
    """Why H can't be used with the cage corners src, or None if it can."""
    if not np.isfinite(H).all():
        return "Matrix has values that are not finite"
    if not horizon_clear(H, src):
        return "Matrix sends part of the cage to infinity"
    d = apply_H(H, src)
    size = np.linalg.svd(d - d.mean(0), compute_uv=False)
    if not size[2] > 1e-6 * size[0]:
        return "Matrix flattens the cage"
    return None


_NUMBER = re.compile(r"(?<![\w.])[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?(?![\w.])")


def parse_matrix(text):
    """The 4x4 in text, row by row, or None if it isn't exactly 16 numbers.

    Reads what Copy Matrix writes, and other ways of printing a matrix: a nested
    list, a NumPy array, a mathutils Matrix, JSON or plain columns.
    """
    if re.search(r"\b(?:nan|inf|infinity)\b", text, re.IGNORECASE):
        return None
    values = [float(v) for v in _NUMBER.findall(text)]
    return np.array(values).reshape(4, 4) if len(values) == 16 else None


# ---------------------------------------------------------------------------
# scene helpers
# ---------------------------------------------------------------------------


def _mesh_object(name, coll):
    ob = bpy.data.objects.get(name)
    if ob is None:
        ob = bpy.data.objects.new(name, bpy.data.meshes.new(name))
        coll.objects.link(ob)
    elif ob.name not in coll.objects:
        coll.objects.link(ob)
    return ob


def _positions(empties):
    return np.array([list(e.location) for e in empties], float)


def _rebuild_wire(scene, pts):
    wire = _mesh_object(WIRE_NAME, get_collection())
    wire.matrix_world = Matrix.Identity(4)
    wire.hide_select = True
    me = wire.data
    me.clear_geometry()
    me.from_pydata([tuple(p) for p in pts], box_edges(), [])
    me.update()


def _set_matrix(scene, H):
    """Store H for display, and in double precision on the cage."""
    values = [float(v) for v in np.asarray(H).reshape(16)]
    scene.homography.matrix = values
    cage = scene.objects.get(CAGE_NAME)
    if cage is not None:
        cage[MATRIX_KEY] = values


def _get_matrix(scene):
    """The current H, in double precision where the cage has it.

    Blender's float properties are single precision, which far from the world
    origin is enough to put the result in the wrong place. The property still
    wins if the two disagree (no cage, an older file, or a script set it).
    """
    shown = np.array(scene.homography.matrix, float)
    cage = scene.objects.get(CAGE_NAME)
    if cage is not None and MATRIX_KEY in cage:
        exact = np.array(cage[MATRIX_KEY], float)
        if np.array_equal(exact.astype(np.float32), shown.astype(np.float32)):
            return exact.reshape(4, 4)
    return shown.reshape(4, 4)


def _world_verts(me, matrix):
    """World-space vertices of a mesh in double precision.

    `matrix_world @ v.co` returns single precision, which rounds each vertex
    separately and so bends flat faces, more so the further from the origin.
    """
    co = np.empty(len(me.vertices) * 3, np.float32)
    me.vertices.foreach_get("co", co)
    M = np.array(matrix, float)
    return co.reshape(-1, 3).astype(float) @ M[:3, :3].T + M[:3, 3]


def _set_warped_mesh(ob, warped, edges, faces):
    """Fill ob's mesh with world-space vertices, stored about their own centre.

    Mesh coordinates are single precision: keeping them small, with the offset in
    the object's location, is what keeps flat faces flat far from the origin.
    """
    origin = ((warped.min(0) + warped.max(0)) / 2).astype(np.float32).astype(float)
    me = ob.data
    me.clear_geometry()
    me.from_pydata((warped - origin).tolist(), edges, faces)
    me.update()
    ob.matrix_world = Matrix.Translation(origin.tolist())


def _warped_target(scene, H):
    """Return (warped_verts, (edges, faces)) for the target with modifiers applied."""
    tgt = scene.homography.target
    if not tgt or tgt.type != "MESH":
        return None, None
    mw = tgt.matrix_world
    me = None
    ob_eval = None
    try:
        deps = bpy.context.evaluated_depsgraph_get()
        ob_eval = tgt.evaluated_get(deps)
        me = ob_eval.to_mesh()
    except Exception:
        me = None

    if me is not None and len(me.vertices):
        base = _world_verts(me, mw)
        faces = [tuple(p.vertices) for p in me.polygons]
        edges = [] if faces else [tuple(e.vertices) for e in me.edges]
        warped = apply_H(H, base)
        ob_eval.to_mesh_clear()
        return warped, (edges, faces)

    if ob_eval is not None:
        ob_eval.to_mesh_clear()
    # fallback: base mesh, no modifiers
    if not len(tgt.data.vertices):
        return None, None
    base = _world_verts(tgt.data, mw)
    faces = [tuple(p.vertices) for p in tgt.data.polygons]
    edges = [] if faces else [tuple(e.vertices) for e in tgt.data.edges]
    return apply_H(H, base), (edges, faces)


def _rebuild_preview(scene, H):
    if not scene.homography.preview:
        pv = bpy.data.objects.get(PREVIEW_NAME)
        if pv:
            pv.hide_viewport = True
        return
    warped, topo = _warped_target(scene, H)
    if warped is None:
        return
    edges, faces = topo
    pv = _mesh_object(PREVIEW_NAME, get_collection())
    pv.hide_select = True
    pv.hide_viewport = False
    _set_warped_mesh(pv, warped, edges, faces)


# ---------------------------------------------------------------------------
# core: detect the grabbed corner, hold neighbours+antipode, solve, propagate
# ---------------------------------------------------------------------------


def _last_corners(cage, scene, src):
    """Corner positions as last solved, kept on the cage so files and undo have them."""
    if CORNERS_KEY in cage:
        return np.array(cage[CORNERS_KEY], float).reshape(8, 3)
    return apply_H(_get_matrix(scene), src)  # a file from an older version


def _set_corners(empties, pts):
    for e, now, p in zip(empties, _positions(empties), pts):
        if not np.array_equal(now.astype(np.float32), p.astype(np.float32)):
            e.location = p.tolist()


def _set_cage(scene, cage, empties, pts, H):
    """Move the corners to pts, and everything that depends on them with H."""
    global _updating
    _updating = True
    try:
        _set_corners(empties, pts)
        cage[CORNERS_KEY] = _positions(empties).ravel().tolist()
        _set_matrix(scene, H)
        _rebuild_wire(scene, pts)
        _rebuild_preview(scene, H)
    finally:
        _updating = False


def propagate(scene):
    global _updating
    if _updating:
        return
    cage = scene.objects.get(CAGE_NAME)
    empties = corner_empties(scene)
    if cage is None or not empties or SRC_KEY not in cage:
        return

    src = np.asarray(cage[SRC_KEY], float).reshape(8, 3)
    cur = _positions(empties)
    diag = float(np.linalg.norm(src.max(0) - src.min(0))) or 1.0
    eps = 1e-7 * diag

    prev = _last_corners(cage, scene, src)
    d = np.linalg.norm(cur - prev, axis=1)
    g = int(np.argmax(d))
    if d[g] < eps:
        return  # nothing meaningful moved

    five = [g, g ^ 1, g ^ 2, g ^ 4, g ^ 7]  # grabbed + 3 neighbours + antipode
    others = [i for i in range(8) if i not in five]

    H = solve_homography_3d(src[five], cur[five])

    # a corner dragged on to or through a plane of 3 held corners has no valid
    # cage: near the plane H blows up, and beyond it the cage crosses the horizon.
    # Put it back where it was last valid
    if np.abs(
        apply_H(H, src[five]) - cur[five]
    ).max() > 1e-3 * diag or not horizon_clear(H, src):
        _updating = True
        try:
            _set_corners(empties, prev)
        finally:
            _updating = False
        return

    cur[others] = apply_H(H, src[others])
    _set_cage(scene, cage, empties, cur, H)


@persistent
def homography_depsgraph_handler(scene, depsgraph):
    # catches native grab (G) of a corner empty; the gizmo drag calls propagate directly
    if _updating:
        return
    if not any(
        u.id is not None and u.id.name.startswith(CORNER_PREFIX)
        for u in depsgraph.updates
    ):
        return
    propagate(scene)


# ---------------------------------------------------------------------------
# operators
# ---------------------------------------------------------------------------


def _world_bbox_corners(ob):
    """Corners of the mesh's world bounding box, given some depth where it is flat.

    A cage with no thickness has no unique homography, so none of its corners
    could be dragged.
    """
    pts = _world_verts(ob.data, ob.matrix_world)
    lo, hi = pts.min(0), pts.max(0)
    size = float((hi - lo).max())
    flat = hi - lo <= 1e-3 * size
    pad = 0.05 * size if size > 1e-6 else 1.0
    mid = (lo + hi) / 2
    lo, hi = np.where(flat, mid - pad, lo), np.where(flat, mid + pad, hi)
    ax = (lo, hi)
    return [(ax[x][0], ax[y][1], ax[z][2]) for (x, y, z) in corner_order()]


class HOMOGRAPHY_OT_drag_corner(Operator):
    """Modal view-plane drag of one corner, invoked by its gizmo dot"""

    bl_idname = "homography.drag_corner"
    bl_label = "Drag Homography Corner"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1)

    def invoke(self, context, event):
        empties = corner_empties(context.scene)
        if not (0 <= self.index < len(empties)):
            return {"CANCELLED"}
        self.rv3d = context.region_data
        self.region = context.region
        if self.rv3d is None or self.region is None:
            return {"CANCELLED"}
        self.empty = empties[self.index]
        self.start = self.empty.location.copy()
        context.window_manager.modal_handler_add(self)
        return {"RUNNING_MODAL"}

    def modal(self, context, event):
        if event.type == "MOUSEMOVE":
            coord = (event.mouse_region_x, event.mouse_region_y)
            loc = view3d_utils.region_2d_to_location_3d(
                self.region, self.rv3d, coord, self.start
            )
            if loc is not None:
                self.empty.location = loc
                propagate(context.scene)  # immediate re-solve
            return {"RUNNING_MODAL"}
        if event.type == "LEFTMOUSE" and event.value == "RELEASE":
            return {"FINISHED"}
        if event.type in {"RIGHTMOUSE", "ESC"} and event.value == "PRESS":
            self.empty.location = self.start
            propagate(context.scene)
            return {"CANCELLED"}
        return {"RUNNING_MODAL"}


class HOMOGRAPHY_OT_build(Operator):
    bl_idname = "homography.build"
    bl_label = "Build Cage"
    bl_description = "Create the source cuboid and 8 corner handles"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        coll = get_collection()

        ob = context.active_object
        if ob and ob.type == "MESH" and len(ob.data.vertices):
            src = _world_bbox_corners(ob)
            scene.homography.target = ob
        else:
            c = scene.cursor.location
            src = [
                (c.x + (x * 2 - 1), c.y + (y * 2 - 1), c.z + (z * 2 - 1))
                for (x, y, z) in corner_order()
            ]

        cage = scene.objects.get(CAGE_NAME) or bpy.data.objects.new(CAGE_NAME, None)
        if cage.name not in coll.objects:
            coll.objects.link(cage)
        cage.empty_display_size = 0.01
        cage.hide_select = True
        cage[SRC_KEY] = [float(v) for p in src for v in p]

        size = float(np.linalg.norm(np.ptp(np.asarray(src), axis=0))) * 0.03 + 1e-3
        empties = []
        for i, p in enumerate(src):
            name = f"{CORNER_PREFIX}{i}"
            e = scene.objects.get(name) or bpy.data.objects.new(name, None)
            if e.name not in coll.objects:
                coll.objects.link(e)
            e.parent = None
            e.empty_display_type = "SPHERE"
            e.empty_display_size = size
            empties.append(e)

        _set_cage(scene, cage, empties, np.asarray(src, float), np.eye(4))
        for a in context.screen.areas:
            if a.type == "VIEW_3D":
                a.tag_redraw()
        self.report(
            {"INFO"}, "Cage built — drag a corner; neighbours + opposite stay fixed"
        )
        return {"FINISHED"}


class HOMOGRAPHY_OT_reset(Operator):
    bl_idname = "homography.reset"
    bl_label = "Reset Corners"
    bl_description = "Return every corner to the source cuboid (identity)"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        cage = scene.objects.get(CAGE_NAME)
        empties = corner_empties(scene)
        if cage is None or not empties or SRC_KEY not in cage:
            self.report({"WARNING"}, "No cage")
            return {"CANCELLED"}
        src = np.asarray(cage[SRC_KEY], float).reshape(8, 3)
        _set_cage(scene, cage, empties, src, np.eye(4))
        return {"FINISHED"}


class HOMOGRAPHY_OT_bake(Operator):
    bl_idname = "homography.bake"
    bl_label = "Bake Result"
    bl_description = "Write the warped target to a new, independent mesh object"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        H = _get_matrix(scene)
        warped, topo = _warped_target(scene, H)
        if warped is None:
            self.report({"WARNING"}, "Set a mesh Target first")
            return {"CANCELLED"}
        edges, faces = topo
        me = bpy.data.meshes.new(RESULT_NAME)
        ob = bpy.data.objects.new(RESULT_NAME, me)
        _set_warped_mesh(ob, warped, edges, faces)
        context.scene.collection.objects.link(ob)
        self.report({"INFO"}, f"Baked '{ob.name}'")
        return {"FINISHED"}


class HOMOGRAPHY_OT_clear(Operator):
    bl_idname = "homography.clear"
    bl_label = "Clear Cage"
    bl_description = "Delete the cage, handles, wireframe and preview"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        for name in [CAGE_NAME, WIRE_NAME, PREVIEW_NAME] + [
            f"{CORNER_PREFIX}{i}" for i in range(8)
        ]:
            ob = bpy.data.objects.get(name)
            if ob:
                data = ob.data
                bpy.data.objects.remove(ob, do_unlink=True)
                if isinstance(data, bpy.types.Mesh) and data.users == 0:
                    bpy.data.meshes.remove(data)
        return {"FINISHED"}


class HOMOGRAPHY_OT_copy_matrix(Operator):
    bl_idname = "homography.copy_matrix"
    bl_label = "Copy Matrix"
    bl_description = "Copy the 4x4 as a Python nested list"

    def execute(self, context):
        rows = _get_matrix(context.scene).tolist()
        txt = (
            "H = [\n"
            + ",\n".join("    [" + ", ".join(repr(v) for v in r) + "]" for r in rows)
            + "\n]\n"
        )
        context.window_manager.clipboard = txt
        self.report({"INFO"}, "Matrix copied")
        return {"FINISHED"}


class HOMOGRAPHY_OT_paste_matrix(Operator):
    bl_idname = "homography.paste_matrix"
    bl_label = "Paste Matrix"
    bl_description = (
        "Set the cage from a 4x4 on the clipboard, as Copy Matrix writes it"
    )
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        scene = context.scene
        cage = scene.objects.get(CAGE_NAME)
        empties = corner_empties(scene)
        if cage is None or not empties or SRC_KEY not in cage:
            self.report({"WARNING"}, "Build a cage first")
            return {"CANCELLED"}
        H = parse_matrix(context.window_manager.clipboard)
        if H is None:
            self.report({"WARNING"}, "Clipboard is not a 4x4 matrix (16 numbers)")
            return {"CANCELLED"}
        src = np.asarray(cage[SRC_KEY], float).reshape(8, 3)
        problem = matrix_problem(H, src)
        if problem:
            self.report({"WARNING"}, problem)
            return {"CANCELLED"}
        _set_cage(scene, cage, empties, apply_H(H, src), H)
        self.report({"INFO"}, "Matrix pasted")
        return {"FINISHED"}


# ---------------------------------------------------------------------------
# gizmos: a draggable dot per corner
#   * matrix_basis is refreshed every redraw so each dot tracks its corner
#   * clicking a dot invokes the modal drag operator for that corner index
# ---------------------------------------------------------------------------


class HOMOGRAPHY_GGT_corners(GizmoGroup):
    bl_idname = "HOMOGRAPHY_GGT_corners"
    bl_label = "Homography Corners"
    bl_space_type = "VIEW_3D"
    bl_region_type = "WINDOW"
    bl_options = {"3D", "PERSISTENT"}

    @classmethod
    def poll(cls, context):
        return bool(corner_empties(context.scene))

    def setup(self, context):
        self.corner_gizmos = []
        self._built = ""
        self._build(context)

    def _build(self, context):
        self.gizmos.clear()
        self.corner_gizmos = []
        empties = corner_empties(context.scene)
        for i, e in enumerate(empties):
            gz = self.gizmos.new("GIZMO_GT_move_3d")
            op = gz.target_set_operator("homography.drag_corner")
            op.index = i
            gz.draw_options = {"FILL"}
            gz.scale_basis = 0.16
            gz.color = (0.15, 0.6, 1.0)
            gz.alpha = 0.6
            gz.color_highlight = (0.4, 0.9, 1.0)
            gz.alpha_highlight = 1.0
            gz.use_draw_modal = True
            self.corner_gizmos.append(gz)
        self._built = ",".join(e.name for e in empties)

    def refresh(self, context):
        if ",".join(e.name for e in corner_empties(context.scene)) != self._built:
            self._build(context)

    def draw_prepare(self, context):
        empties = corner_empties(context.scene)
        for gz, e in zip(self.corner_gizmos, empties):
            gz.matrix_basis = Matrix.Translation(e.location)


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------


class HomographyProps(PropertyGroup):
    matrix: FloatVectorProperty(
        size=16, default=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1]
    )
    target: PointerProperty(
        type=bpy.types.Object,
        name="Target",
        description="Mesh to warp",
        poll=lambda self, o: o.type == "MESH",
    )
    preview: BoolProperty(
        name="Live Preview",
        default=True,
        update=lambda self, ctx: _rebuild_preview(ctx.scene, _get_matrix(ctx.scene)),
    )


class HOMOGRAPHY_PT_panel(Panel):
    bl_label = "Homography Cage"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "Homography"

    def draw(self, context):
        layout = self.layout
        props = context.scene.homography

        row = layout.row(align=True)
        row.operator("homography.build", icon="MESH_CUBE")
        row.operator("homography.reset", icon="LOOP_BACK", text="")
        row.operator("homography.clear", icon="TRASH", text="")

        layout.prop(props, "target")
        layout.prop(props, "preview")
        layout.operator("homography.bake", icon="CHECKMARK")

        box = layout.box()
        box.label(text="H   (H·[x y z 1] ∝ [x' y' z' 1])")
        m = props.matrix
        for r in range(4):
            row = box.row(align=True)
            for c in range(4):
                row.label(text=f"{m[r * 4 + c]:.4f}")
        row = layout.row(align=True)
        row.operator("homography.copy_matrix", icon="COPYDOWN")
        row.operator("homography.paste_matrix", icon="PASTEDOWN")


classes = (
    HomographyProps,
    HOMOGRAPHY_OT_drag_corner,
    HOMOGRAPHY_OT_build,
    HOMOGRAPHY_OT_reset,
    HOMOGRAPHY_OT_bake,
    HOMOGRAPHY_OT_clear,
    HOMOGRAPHY_OT_copy_matrix,
    HOMOGRAPHY_OT_paste_matrix,
    HOMOGRAPHY_GGT_corners,
    HOMOGRAPHY_PT_panel,
)


def register():
    for c in classes:
        bpy.utils.register_class(c)
    bpy.types.Scene.homography = PointerProperty(type=HomographyProps)
    if homography_depsgraph_handler not in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.append(homography_depsgraph_handler)


def unregister():
    if homography_depsgraph_handler in bpy.app.handlers.depsgraph_update_post:
        bpy.app.handlers.depsgraph_update_post.remove(homography_depsgraph_handler)
    if hasattr(bpy.types.Scene, "homography"):
        del bpy.types.Scene.homography
    for c in reversed(classes):
        bpy.utils.unregister_class(c)


if __name__ == "__main__":
    register()
