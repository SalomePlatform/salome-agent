# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import json

from executor.geom.helpers import get_shape, tool, _gui_call
from executor.study_naming import set_sobject_name, validate_study_name


def _owned_shape(executor, name: str):
    if name in executor.geom_bindings:
        return executor.geom_bindings[name]
    try:
        get_shape(executor, name)
    except KeyError:
        raise KeyError(name)
    raise ValueError(
        f"{name} is an existing object not built in this session; display properties "
        "can only be changed on shapes built by this conversation")


@tool("set_color", category="display",
      description='Set the display colour of `shape` (r/g/b 0-255). Apply once, last, on the final shape.',
      schema={"type": "object", "properties": {"shape": {"type": "string"}, "red": {"type": "integer", "minimum": 0, "maximum": 255}, "green": {"type": "integer", "minimum": 0, "maximum": 255}, "blue": {"type": "integer", "minimum": 0, "maximum": 255}}, "required": ["shape", "red", "green", "blue"]},
      arg_types={"red": int, "green": int, "blue": int})
def tool_set_color(executor, args: dict):
    # Live call for immediate GUI update
    shape = _owned_shape(executor, args["shape"])
    # Import SALOMEDS at call time
    try:
        from salome.kernel import SALOMEDS
    except ImportError:  # SALOME <= 9.16 layout
        import SALOMEDS
    color = SALOMEDS.Color(args["red"] / 255.0, args["green"] / 255.0, args["blue"] / 255.0)
    shape.SetColor(color)

    # Record for codegen: no out_vars, no publish, method_call emit
    return {
        "ok": True,
        "records": [{
            "fn": "SetColor",
            "args": [{"kind": "salomeds_color", "value": [args["red"], args["green"], args["blue"]]}],
            "out_vars": [],
            "publish": None,
            "emit": "method_call",
            "recv": args["shape"],
        }],
        "sanity": {"ok": True},
    }


@tool("set_transparency", category="display",
      description='Set display transparency of `shape` (0 opaque .. 1 invisible).',
      schema={"type": "object", "properties": {"shape": {"type": "string"}, "transparency": {"type": "number", "minimum": 0.0, "maximum": 1.0}}, "required": ["shape", "transparency"]},
      arg_types={"transparency": float})
def tool_set_transparency(executor, args: dict):
    shape = _owned_shape(executor, args["shape"])
    # Best-effort live GUI update. Headless (no GUI process),
    # ImportComponentGUI itself can raise -- keep the whole thing guarded,
    # the codegen `gui_call` emit is wrapped the same way.
    _gui_call(executor, shape, "setTransparency", args["transparency"])

    # Record for codegen: no out_vars, no publish, gui_call emit
    return {
        "ok": True,
        "records": [{
            "fn": "setTransparency",
            "args": [{"kind": "literal", "value": args["transparency"]}],
            "out_vars": [],
            "publish": None,
            "emit": "gui_call",
            "recv": args["shape"],
        }],
        "sanity": {"ok": True},
    }


@tool("set_display_mode", category="display",
      description='Set display mode of `shape` (0=wireframe, 1=shading, 2=shading+edges).',
      schema={"type": "object", "properties": {"shape": {"type": "string"}, "mode": {"type": "integer", "enum": [0, 1, 2], "description": "0=wireframe, 1=shading, 2=shading+edges"}}, "required": ["shape", "mode"]},
      arg_types={"mode": int})
def tool_set_display_mode(executor, args: dict):
    shape = _owned_shape(executor, args["shape"])
    _gui_call(executor, shape, "setDisplayMode", args["mode"])

    # Record for codegen: no out_vars, no publish, gui_call emit
    return {
        "ok": True,
        "records": [{
            "fn": "setDisplayMode",
            "args": [{"kind": "literal", "value": args["mode"]}],
            "out_vars": [],
            "publish": None,
            "emit": "gui_call",
            "recv": args["shape"],
        }],
        "sanity": {"ok": True},
    }


def _resolve_owned_geom_var(executor, raw_name: str) -> str | None:
    if raw_name in executor.geom_bindings:
        return raw_name
    study_names = getattr(executor, "study_names", None) or {}
    for var, disp in study_names.items():
        if disp == raw_name and var in executor.geom_bindings:
            return var
    return None


@tool("rename_object", category="display",
      description='Rename a GEOM shape (session-built or pre-existing) in the SALOME Object Browser. Session handles still work in later calls.',
      schema={"type": "object", "properties": {"name": {"type": "string", "description": "published handle or current name"}, "new_name": {"type": "string", "description": "new name in the Object Browser"}}, "required": ["name", "new_name"]},
      arg_types={})
def tool_rename_object(executor, args: dict):
    raw_name = args["name"]
    new_name = validate_study_name(args.get("new_name"))
    salome = (getattr(executor, "namespace", None) or {}).get("salome")
    study = getattr(salome, "myStudy", None) if salome is not None else None
    var = _resolve_owned_geom_var(executor, raw_name)
    if new_name != var and new_name in executor.geom_bindings:
        raise ValueError(f"{new_name!r} is already the handle of another GEOM shape")

    if var is not None:
        shape = executor.geom_bindings[var]
        study_names = getattr(executor, "study_names", None)
        old_display = (study_names or {}).get(var, var)
        if study is not None:
            sobj = None
            if hasattr(salome, "ObjectToID"):
                try:
                    sobj = study.FindObjectID(salome.ObjectToID(shape))
                except Exception:
                    sobj = None
            if sobj is None:
                found = study.FindObjectByName(old_display, "GEOM")
                if not found and old_display != var:
                    found = study.FindObjectByName(var, "GEOM")
                sobj = found[0] if found else None
            if sobj is None:
                raise ValueError(f"no GEOM study object found for {var!r}")
            sid = sobj.GetID()
            for existing in study.FindObjectByName(new_name, "GEOM"):
                live = existing.GetAllAttributes() if hasattr(existing, "GetAllAttributes") else True
                if live and existing.GetID() != sid:
                    raise ValueError(f"an object named {new_name!r} already exists in GEOM")
            set_sobject_name(study, sobj, new_name)
        if hasattr(shape, "SetName"):
            try:
                shape.SetName(new_name)
            except Exception:
                pass
        if study_names is not None:
            study_names[var] = new_name
        code = (f"salome.myStudy.NewBuilder().SetName("
                f"salome.myStudy.FindObjectID(salome.ObjectToID({var})), {new_name!r})")
        return {
            "ok": True,
            "name": var,
            "old_name": old_display,
            "new_name": new_name,
            "foreign": False,
            "records": [{
                "fn": "SetName",
                "emit": "stmt",
                "code": code,
                "args": [{"kind": "expr", "value": "", "refs": [var]}],
                "out_vars": [],
                "publish": None,
                "recv": var,
            }],
            "sanity": {"ok": True},
        }

    # Pre-existing (foreign) GEOM object in the open study
    if study is None or not hasattr(study, "FindObjectByName"):
        raise KeyError(raw_name)
    from agent_server.backend import resolve_study_object
    try:
        sobj, _ = resolve_study_object(executor, raw_name, ("GEOM",))
    except LookupError:
        raise KeyError(raw_name)
    sid = sobj.GetID()
    for existing in study.FindObjectByName(new_name, "GEOM"):
        live = existing.GetAllAttributes() if hasattr(existing, "GetAllAttributes") else True
        if live and existing.GetID() != sid:
            raise ValueError(f"an object named {new_name!r} already exists in GEOM")
    old_display = sobj.GetName() if hasattr(sobj, "GetName") else raw_name
    set_sobject_name(study, sobj, new_name)
    if hasattr(sobj, "GetObject"):
        try:
            obj = sobj.GetObject()
        except Exception:
            obj = None
        if obj is not None and hasattr(obj, "SetName"):
            try:
                obj.SetName(new_name)
            except Exception:
                pass
    code = (f"salome.myStudy.NewBuilder().SetName("
            f"salome.myStudy.FindObjectID(salome.ObjectToID("
            f"find_object({json.dumps(old_display)}, \"GEOM\"))), {new_name!r})")
    return {
        "ok": True,
        "name": new_name,
        "old_name": old_display,
        "new_name": new_name,
        "foreign": True,
        "records": [{
            "fn": "SetName",
            "emit": "stmt",
            "code": code,
            "args": [],
            "out_vars": [],
            "publish": None,
            "keep": True,
        }],
        "sanity": {"ok": True},
    }
