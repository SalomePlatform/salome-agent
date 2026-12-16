# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from executor.geom.helpers import _check_shape, get_shape, tool
from executor.geom.results import _shape_info


@tool("check_shape", category="query",
      description='Report whether `shape` is a valid geometry, with a diagnostic message.',
      schema={"type": "object", "properties": {"shape": {"type": "string"}}, "required": ["shape"]},
      arg_types={})
def tool_check_shape(executor, args: dict):
    geompy = executor.namespace["geompy"]
    shape, _ = get_shape(executor, args["shape"])
    is_valid, msg = _check_shape(geompy, shape)
    return {"ok": bool(is_valid), "records": [], "sanity": {"ok": bool(is_valid), "message": msg}}


@tool("list_study_objects", category="query",
      description='List the names of every object currently published in the study.',
      schema={"type": "object", "properties": {}},
      arg_types={})
def tool_list_study_objects(executor, args: dict):
    names = list(executor.geom_bindings.keys())
    if hasattr(executor, "list_study"):
        try:
            for item in executor.list_study():
                if item.get("component") == "GEOM" and item["name"] not in names:
                    names.append(item["name"])
        except Exception:
            pass
    out = {"ok": True, "records": [], "sanity": {"ok": True}, "names": names}
    study_names = getattr(executor, "study_names", None) or {}
    renamed = {k: v for k, v in study_names.items() if k in executor.geom_bindings and v != k}
    if renamed:
        out["display_names"] = renamed
    return out


@tool("measure", category="query",
      description='Report bbox/size/centre (mm) of one or more published shapes by name. Use it to check where a shape landed and to see upstream shapes you did not build.',
      schema={"type": "object", "properties": {"names": {"type": "array", "items": {"type": "string"}, "description": "published shape names to measure"}}, "required": ["names"]},
      arg_types={})
def tool_measure(executor, args: dict):
    geompy = executor.namespace["geompy"]
    out = {}
    for name in args["names"]:
        try:
            shape, _ = get_shape(executor, name)
        except (KeyError, LookupError, ValueError):
            shape = None
        out[name] = _shape_info(geompy, shape) if shape is not None else None
    return {"ok": True, "records": [], "sanity": {"ok": True}, "measurements": out}
