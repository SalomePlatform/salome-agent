# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import math

from executor.geom.helpers import _check_shape, get_shape, tool, _check_sub_ids, _next_name, _publish, _resolve_axis


@tool("make_prism", category="swept",
      description='Linear extrusion of a face/wire/edge by the vector (dx, dy, dz).',
      schema={"type": "object", "properties": {"base": {"type": "string", "description": "face/wire/edge to extrude"}, "dx": {"type": "number"}, "dy": {"type": "number"}, "dz": {"type": "number"}}, "required": ["base", "dx", "dy", "dz"]},
      arg_types={"dx": float, "dy": float, "dz": float})
def tool_make_prism(executor, args: dict):
    geompy = executor.namespace["geompy"]
    base, base_ref = get_shape(executor, args["base"])
    prism = geompy.MakePrismDXDYDZ(base, args["dx"], args["dy"], args["dz"])
    is_valid, msg = _check_shape(geompy, prism)
    if not is_valid:
        return {"ok": False, "error": f"make_prism: CheckShape failed ({msg})"}
    name = _next_name(executor, "prism")
    _publish(executor, prism, name)
    return {
        "ok": True,
        "records": [{
            "fn": "MakePrismDXDYDZ",
            "args": [base_ref,
                     {"kind": "literal", "value": args["dx"]},
                     {"kind": "literal", "value": args["dy"]},
                     {"kind": "literal", "value": args["dz"]}],
            "out_vars": [name],
            "publish": [name],
        }],
        "sanity": {"ok": True},
    }


@tool("make_revolution", category="swept",
      description='Revolve a face/wire/edge about `axis` by angle_deg. The profile must not cross the axis; an edge lying on the axis is fine (a full 360-degree revolve of it gives a solid). The order of the profile points (clockwise or not) does not matter.',
      schema={"type": "object", "properties": {"base": {"type": "string", "description": "face/wire/edge to revolve"}, "axis": {"description": "\"OX\"/\"OY\"/\"OZ\" or published vector name", "oneOf": [{"type": "string", "enum": ["OX", "OY", "OZ"]}, {"type": "string"}]}, "angle_deg": {"type": "number", "description": "rotation angle in degrees"}}, "required": ["base", "axis", "angle_deg"]},
      arg_types={"angle_deg": float})
def tool_make_revolution(executor, args: dict):
    geompy = executor.namespace["geompy"]
    base, base_ref = get_shape(executor, args["base"])
    records = []
    axis = _resolve_axis(executor, args["axis"], records)
    angle_rad = math.radians(args["angle_deg"])
    rev = geompy.MakeRevolution(base, executor.geom_bindings[axis], angle_rad)
    is_valid, msg = _check_shape(geompy, rev)
    if not is_valid:
        return {"ok": False, "error": f"make_revolution: CheckShape failed ({msg})"}
    name = _next_name(executor, "rev")
    _publish(executor, rev, name)
    records.append({
        "fn": "MakeRevolution",
        "args": [base_ref,
                 {"kind": "ref", "value": axis},
                 {"kind": "literal", "value": angle_rad}],
        "out_vars": [name],
        "publish": [name],
    })
    return {
        "ok": True,
        "records": records,
        "sanity": {"ok": True},
    }


@tool("make_pipe", category="swept",
      description='Sweep a cross-section `base` along a `path` wire/edge.',
      schema={"type": "object", "properties": {"base": {"type": "string", "description": "cross-section to sweep"}, "path": {"type": "string", "description": "wire/edge to sweep along"}}, "required": ["base", "path"]},
      arg_types={})
def tool_make_pipe(executor, args: dict):
    geompy = executor.namespace["geompy"]
    base, base_ref = get_shape(executor, args["base"])
    path, path_ref = get_shape(executor, args["path"])
    pipe = geompy.MakePipe(base, path)
    is_valid, msg = _check_shape(geompy, pipe)
    if not is_valid:
        return {"ok": False, "error": f"make_pipe: CheckShape failed ({msg})"}
    name = _next_name(executor, "pipe")
    _publish(executor, pipe, name)
    return {
        "ok": True,
        "records": [{
            "fn": "MakePipe",
            "args": [base_ref, path_ref],
            "out_vars": [name],
            "publish": [name],
        }],
        "sanity": {"ok": True},
    }


_FLAT_FACE_KINDS = {"PLANE", "PLANAR", "POLYGON", "DISK_CIRCLE", "DISK_ELLIPSE"}


def _face_kind(geompy, shape, fid) -> str | None:
    try:
        return str(geompy.KindOfShape(geompy.GetSubShape(shape, [fid]))[0])
    except Exception:  # noqa: BLE001 — best-effort hint only
        return None


def _curved_open_face_note(geompy, shape, faces) -> str:
    """Opening a curved face (a cylinder's or cone's side) is what makes
    MakeThickSolid fail with "Offset driver failed" at any thickness — checked
    live. Name the curved ones and the flat faces to open instead."""
    curved = [f for f in faces if (k := _face_kind(geompy, shape, f)) and k not in _FLAT_FACE_KINDS]
    if not curved:
        return ""
    try:
        flat = [f for f in geompy.SubShapeAllIDs(shape, geompy.ShapeType["FACE"])
                if _face_kind(geompy, shape, f) in _FLAT_FACE_KINDS]
    except Exception:  # noqa: BLE001
        flat = []
    note = f" — hint: face {curved} is curved; the open face must be flat"
    return note + (f", e.g. one of {flat}" if flat else "")


def _unchanged(geompy, before, after) -> bool:
    """A MakeThickSolid that silently returned its input: a filleted solid
    hollowed with inside=True comes back with the same volume and face count."""
    try:
        face = geompy.ShapeType["FACE"]
        if len(geompy.SubShapeAll(before, face)) != len(geompy.SubShapeAll(after, face)):
            return False
        v0, v1 = geompy.BasicProperties(before)[2], geompy.BasicProperties(after)[2]
        return abs(v1 - v0) <= 1e-6 * max(abs(v0), 1.0)
    except Exception:  # noqa: BLE001 — a failed measurement must not fail the tool
        return False


@tool("make_thick_solid", category="swept",
      description='Hollow a solid into a shell of wall thickness `thickness`. `faces` lists face subshape IDs to leave open (required -- a closed solid cannot be thickened). inside=true puts the wall inside the original surface (outer size kept); inside=false puts it outside (the part grows by `thickness`).',
      schema={"type": "object", "properties": {"shape": {"type": "string", "description": "shape to thicken"}, "thickness": {"type": "number"}, "faces": {"type": "array", "items": {"type": "integer"}, "description": "face subshape IDs to remove (open) -- required; a closed solid cannot be thickened without at least one"}, "inside": {"type": "boolean", "default": False}}, "required": ["shape", "thickness", "faces"]},
      arg_types={"thickness": float})
def tool_make_thick_solid(executor, args: dict):
    geompy = executor.namespace["geompy"]
    shape, shape_ref = get_shape(executor, args["shape"])
    inside = args.get("inside", False)
    # MakeThickSolid on a closed solid fails ("Offset driver failed") unless
    # some faces are removed to open it -- theFacesIDs is effectively
    # required. Callers pass explicit face subshape IDs (nicer selection
    # comes with task 176b).
    faces = args["faces"]
    try:
        _check_sub_ids("make_thick_solid", geompy, shape, args["shape"], faces, "FACE")
    except ValueError as e:
        return {"ok": False, "error": str(e)}
    try:
        thick = geompy.MakeThickSolid(shape, args["thickness"], faces, inside)
    except Exception as e:  # noqa: BLE001 — OCC names the algorithm, not the fix
        return {"ok": False, "error": f"{e}{_curved_open_face_note(geompy, shape, faces)}"}
    is_valid, msg = _check_shape(geompy, thick)
    if not is_valid:
        return {"ok": False, "error": f"make_thick_solid: CheckShape failed ({msg})"}
    if _unchanged(geompy, shape, thick):
        return {"ok": False, "error": (
            f"make_thick_solid: the result is the input unchanged -- same volume and "
            f"faces, nothing was hollowed (OCC gave up on the inside={inside} offset "
            f"without raising). Try inside={not inside}, or hollow before rounding "
            f"the edges next to the open face")}
    name = _next_name(executor, "thick")
    _publish(executor, thick, name)
    return {
        "ok": True,
        "records": [{
            "fn": "MakeThickSolid",
            "args": [shape_ref,
                     {"kind": "literal", "value": args["thickness"]},
                     {"kind": "literal", "value": faces},
                     {"kind": "literal", "value": inside}],
            "out_vars": [name],
            "publish": [name],
        }],
        "sanity": {"ok": True},
    }


@tool("make_filling", category="swept",
      description='A surface filling a set of boundary contour edges/wires.',
      schema={"type": "object", "properties": {"contours": {"type": "array", "items": {"type": "string"}, "description": "edges/wires to fill"}}, "required": ["contours"]},
      arg_types={})
def tool_make_filling(executor, args: dict):
    geompy = executor.namespace["geompy"]
    pairs = [get_shape(executor, c) for c in args["contours"]]
    contours = [p[0] for p in pairs]
    fill = geompy.MakeFilling(contours)
    is_valid, msg = _check_shape(geompy, fill)
    if not is_valid:
        return {"ok": False, "error": f"make_filling: CheckShape failed ({msg})"}
    name = _next_name(executor, "fill")
    _publish(executor, fill, name)
    return {
        "ok": True,
        "records": [{
            "fn": "MakeFilling",
            "args": [{"kind": "list", "value": [p[1] for p in pairs]}],
            "out_vars": [name],
            "publish": [name],
        }],
        "sanity": {"ok": True},
    }
