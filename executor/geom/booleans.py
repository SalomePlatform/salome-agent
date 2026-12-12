# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from executor.geom.helpers import _check_shape, get_shape, tool, _next_name, _publish


def _colour(shape):
    """(r, g, b) 0-255, or None when uncoloured (GEOM answers -1) or unreadable."""
    try:
        c = shape.GetColor()
        rgb = (c.R, c.G, c.B)
    except Exception:
        return None
    if not all(isinstance(v, (int, float)) for v in rgb) or min(rgb) < 0:
        return None
    return tuple(round(v * 255) for v in rgb)


def _carry_colour(executor, out: dict, result, name: str, op: str, sources: list[str]) -> dict:
    """A boolean result is a new object with no colour (checked live). Copy one
    shared operand colour onto it; distinct colours cannot survive, so say so
    (task 246)."""
    shapes = [get_shape(executor, s)[0] for s in sources]
    cols = [_colour(s) for s in shapes]
    if not any(cols):
        return out
    if all(c == cols[0] for c in cols):
        result.SetColor(shapes[0].GetColor())
        out["records"].append({
            "fn": "SetColor",
            "args": [{"kind": "salomeds_color", "value": list(cols[0])}],
            "out_vars": [],
            "publish": None,
            "emit": "method_call",
            "recv": name,
        })
        return out
    parts = ", ".join(f"{s} {c}" if c else f"{s} uncoloured" for s, c in zip(sources, cols))
    out["colour"] = (f"{op}: operands carry different colours ({parts}); {name} has none. "
                     "An object shows one colour — keep the parts as separate objects "
                     "if their colours matter")
    return out


@tool("fuse", category="boolean",
      description='Boolean union of two or more shapes into one.',
      schema={"type": "object", "properties": {"shapes": {"type": "array", "items": {"type": "string"}, "description": "shapes to fuse (2 or more)"}}, "required": ["shapes"]},
      arg_types={})
def tool_fuse(executor, args: dict):
    geompy = executor.namespace["geompy"]
    pairs = [get_shape(executor, s) for s in args["shapes"]]
    shapes = [p[0] for p in pairs]
    refs = [p[1] for p in pairs]
    if len(shapes) == 2:
        result = geompy.MakeFuse(shapes[0], shapes[1])
        fn = "MakeFuse"
    else:
        result = geompy.MakeFuseList(shapes)
        fn = "MakeFuseList"
    is_valid, msg = _check_shape(geompy, result)
    if not is_valid:
        return {"ok": False, "error": f"fuse: CheckShape failed ({msg})"}
    name = _next_name(executor, "fuse")
    _publish(executor, result, name)

    if len(shapes) == 2:
        args_list = [refs[0], refs[1]]
    else:
        args_list = [{"kind": "list", "value": refs}]

    return _carry_colour(executor, {
        "ok": True,
        "records": [{
            "fn": fn,
            "args": args_list,
            "out_vars": [name],
            "publish": [name],
        }],
        "sanity": {"ok": True},
    }, result, name, "fuse", args["shapes"])


@tool("cut", category="boolean",
      description='Boolean subtraction: `main` minus every shape in `tools`.',
      schema={"type": "object", "properties": {"main": {"type": "string", "description": "main shape"}, "tools": {"type": "array", "items": {"type": "string"}, "description": "tool shapes (1 or more)"}}, "required": ["main", "tools"]},
      arg_types={})
def tool_cut(executor, args: dict):
    geompy = executor.namespace["geompy"]
    main, main_ref = get_shape(executor, args["main"])
    tool_pairs = [get_shape(executor, t) for t in args["tools"]]
    tools = [p[0] for p in tool_pairs]
    tool_refs = [p[1] for p in tool_pairs]

    if len(tools) == 1:
        result = geompy.MakeCut(main, tools[0])
        fn = "MakeCut"
        args_list = [main_ref, tool_refs[0]]
    else:
        result = geompy.MakeCutList(main, tools)
        fn = "MakeCutList"
        args_list = [main_ref, {"kind": "list", "value": tool_refs}]

    is_valid, msg = _check_shape(geompy, result)
    if not is_valid:
        return {"ok": False, "error": f"cut: CheckShape failed ({msg})"}
    name = _next_name(executor, "cut")
    _publish(executor, result, name)
    return _carry_colour(executor, {
        "ok": True,
        "records": [{
            "fn": fn,
            "args": args_list,
            "out_vars": [name],
            "publish": [name],
        }],
        "sanity": {"ok": True},
    }, result, name, "cut", [args["main"]])


@tool("common", category="boolean",
      description='Boolean intersection of two or more shapes.',
      schema={"type": "object", "properties": {"shapes": {"type": "array", "items": {"type": "string"}, "description": "shapes to intersect"}}, "required": ["shapes"]},
      arg_types={})
def tool_common(executor, args: dict):
    geompy = executor.namespace["geompy"]
    pairs = [get_shape(executor, s) for s in args["shapes"]]
    shapes = [p[0] for p in pairs]
    refs = [p[1] for p in pairs]
    result = geompy.MakeCommonList(shapes)
    is_valid, msg = _check_shape(geompy, result)
    if not is_valid:
        return {"ok": False, "error": f"common: CheckShape failed ({msg})"}
    name = _next_name(executor, "common")
    _publish(executor, result, name)
    return _carry_colour(executor, {
        "ok": True,
        "records": [{
            "fn": "MakeCommonList",
            "args": [{"kind": "list", "value": refs}],
            "out_vars": [name],
            "publish": [name],
        }],
        "sanity": {"ok": True},
    }, result, name, "common", args["shapes"])


@tool("partition", category="boolean",
      description='Split `shapes` by each other (and optional `tools`), keeping all resulting pieces in one compound.',
      schema={"type": "object", "properties": {"shapes": {"type": "array", "items": {"type": "string"}, "description": "shapes to partition"}, "tools": {"type": "array", "items": {"type": "string"}, "description": "optional tool shapes", "default": []}}, "required": ["shapes"]},
      arg_types={})
def tool_partition(executor, args: dict):
    geompy = executor.namespace["geompy"]
    shape_pairs = [get_shape(executor, s) for s in args["shapes"]]
    tool_pairs = [get_shape(executor, t) for t in args.get("tools", [])]
    shapes = [p[0] for p in shape_pairs]
    tools = [p[0] for p in tool_pairs]
    result = geompy.MakePartition(shapes, tools)
    is_valid, msg = _check_shape(geompy, result)
    if not is_valid:
        return {"ok": False, "error": f"partition: CheckShape failed ({msg})"}
    name = _next_name(executor, "part")
    _publish(executor, result, name)
    return _carry_colour(executor, {
        "ok": True,
        "records": [{
            "fn": "MakePartition",
            "args": [{"kind": "list", "value": [p[1] for p in shape_pairs]},
                     {"kind": "list", "value": [p[1] for p in tool_pairs]}],
            "out_vars": [name],
            "publish": [name],
        }],
        "sanity": {"ok": True},
    }, result, name, "partition", args["shapes"])
