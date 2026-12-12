# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import math

from executor.smesh.state import (
    MAX_ELEMENTS, bind_records, evaluate, mesh_of, mesh_var, record,
    require_shape, shape_ref, state, tool)


def geom_copy(st, obj):
    """A GEOM copy of a SHAPERSTUDY object (geompy refuses sub-shape operations
    on the SHAPERSTUDY object itself); a GEOM object is returned as is. A group's
    own stream does not restore: its sub-shapes are taken from a copy of its
    main shape, which numbers them the same way."""
    kind = type(obj).__name__
    if not kind.startswith("_objref_SHAPER"):
        return obj
    geompy = st.ns["geompy"]
    if kind == "_objref_SHAPER_Group":
        main = geompy.RestoreShape(obj.GetMainShape().GetShapeStream())
        subs = [geompy.GetSubShape(main, [i]) for i in obj.GetSubShapeIndices()]
        return subs[0] if len(subs) == 1 else geompy.MakeCompound(subs)
    return geompy.RestoreShape(obj.GetShapeStream())


def shape_props(executor, name: str) -> dict:
    """Type, area, volume and face count of a published shape or group, measured
    in the module that owns it: a SHAPER shape is never copied to GEOM."""
    expr, owner = shape_ref(executor, name)
    if owner == "shaper":
        from executor.shaper import state as shaper
        if shaper.consumed(executor, name):
            raise LookupError(f"{name} was used up by a later step")
        m = shaper.measure(executor, name)
        return {"type": shaper.shape_type(executor, name), "area": m["area"],
                "volume": m["volume"], "faces": m["faces"]}
    st = state(executor)
    geompy = st.ns["geompy"]
    obj = evaluate(st, expr)
    if owner == "shaper_study":
        obj = geom_copy(st, obj)
    p = geompy.BasicProperties(obj)
    return {"type": str(obj.GetShapeType()).lower(), "area": round(p[1], 4),
            "volume": round(p[2], 4), "faces": geompy.NumberOfFaces(obj)}


# criterion -> (SMESH functor, element type it applies to: 3D first, else 2D)
QUALITY = {
    "aspect_ratio": ("FT_AspectRatio3D", "FT_AspectRatio"),
    "minimum_angle": (None, "FT_MinimumAngle"),
    "scaled_jacobian": ("FT_ScaledJacobian", None),
    "skew": (None, "FT_Skew"),
    "warping": ("FT_Warping3D", "FT_Warping"),
    "volume": ("FT_Volume3D", None),
    "area": (None, "FT_Area"),
}
_REPLY_QUALITY = ("aspect_ratio", "minimum_angle", "scaled_jacobian")


def volume_off(mesh_value: float, shape_value: float):
    if not shape_value:
        return None
    return abs(mesh_value - shape_value) / shape_value


def _spaced(n: int) -> str:
    return f"{n:,}".replace(",", " ")


def cap_refusal(n: int, cap: int) -> str:
    return (f"not computed: about {_spaced(n)} elements predicted, above the "
            f"{_spaced(cap)} limit. Use a larger size, or larger local sizes.")


def failure_line(f: dict) -> str:
    c = ", ".join(str(x) for x in f["centre"])
    return (f"{f['algorithm']} failed on a {f['type']} at ({c}), size {f['size']}: "
            f"{f['reason']}")


def _mesh(st, name, info=None):
    if info is not None:
        v = mesh_var(info, name)
        if v in st.ns:
            return st.ns[v]
        if getattr(info, "mesh_obj", None) is not None:
            return info.mesh_obj
    return st.ns[name]


def counts(st, m) -> dict:
    return {"nodes": m.NbNodes(), "edges": m.NbEdges(), "faces": m.NbFaces(),
            "volumes": m.NbVolumes(), "triangles": m.NbTriangles(),
            "quadrangles": m.NbQuadrangles(), "tetra": m.NbTetras(), "hexa": m.NbHexas(),
            "prism": m.NbPrisms(), "pyramid": m.NbPyramids(),
            "polyhedra": m.NbPolyhedrons()}


_FACE_KINDS = ("Triangle", "Quadrangle", "Polygon")
_VOLUME_KINDS = ("Tetra", "Pyramid", "Hexa", "Penta", "Prism", "Polyhedra")


def evaluated(st, m) -> dict:
    """Element counts per entity type that SMESH's Evaluate() predicts, nodes left out."""
    items = st.ns["SMESH"].EntityType._items
    return {str(items[i]).removeprefix("Entity_"): n
            for i, n in enumerate(m.Evaluate()) if n and str(items[i]) != "Entity_Node"}


def count(counts: dict, dim, rule, bbox) -> "int | None":
    """Elements the mesh will have, or None when nothing can say. Evaluate() counts
    nothing for body fitting and only the end face for Prism: their presets count
    by their own rule. Any other setup that leaves its own dimension uncounted is
    unpredictable."""
    if rule and rule[0] == "grid":
        step = rule[1]
        cells = 1
        for lo, hi in zip(bbox[::2], bbox[1::2]):
            cells *= max(1, math.ceil((hi - lo) / step))
        return cells
    faces = sum(n for k, n in counts.items() if k.endswith(_FACE_KINDS))
    total = sum(counts.values())
    if rule and rule[0] == "layers":
        return total + faces * rule[1]
    volumes = sum(n for k, n in counts.items() if k.endswith(_VOLUME_KINDS))
    if (dim == 3 and not volumes) or (dim == 2 and not faces):
        return None
    return total


def shape_bbox(executor, name: str) -> list:
    expr, owner = shape_ref(executor, name)
    if owner == "shaper":
        from executor.shaper import state as shaper
        return shaper.measure(executor, name)["bbox"]
    st = state(executor)
    return list(st.ns["geompy"].BoundingBox(evaluate(st, expr)))


def predicted(executor, name: str) -> "int | None":
    st = state(executor)
    info = mesh_of(executor, name)
    require_shape(info, name)
    rule = info.count_rule
    bbox = shape_bbox(executor, info.shape) if rule and rule[0] == "grid" and info.shape else None
    return count(evaluated(st, _mesh(st, name, info)), info.dim, rule, bbox)


UNPREDICTED = "SMESH cannot predict the element count of this setup before meshing"


def failures(st, info, m) -> list:
    geompy = st.ns["geompy"]
    shape = None
    out = []
    for e in m.GetComputeErrors():
        if e.subShapeID <= 0:
            out.append({"algorithm": e.algoName, "reason": e.comment or str(e.code),
                        "type": "shape", "centre": [], "size": 0})
            continue
        # Only GEOM resolves SMESH's sub-shape numbering: copied for a failure only.
        if shape is None:
            shape = geom_copy(st, m.GetShape())
        sub = geompy.GetSubShape(shape, [e.subShapeID])
        t = str(sub.GetShapeType()).lower()
        props = geompy.BasicProperties(sub)
        size = {"edge": props[0], "face": props[1], "solid": props[2]}.get(t, 0.0)
        centre = geompy.PointCoordinates(geompy.MakeCDG(sub))
        out.append({"algorithm": e.algoName, "reason": e.comment or str(e.code), "type": t,
                    "centre": [round(x, 3) + 0.0 for x in centre], "size": round(size, 4)})
    return out


def quality(st, m, criterion: str) -> "dict | None":
    SMESH = st.ns["SMESH"]
    f3, f2 = QUALITY[criterion]
    functor = f3 if (f3 and m.NbVolumes()) else (f2 if m.NbFaces() else None)
    if functor is None:
        return None
    lo, hi = m.GetMinMax(getattr(SMESH, functor))
    return {"min": round(lo, 4), "max": round(hi, 4)}


def _describe_hypotheses(m) -> list[str]:
    if not hasattr(m, "GetHypothesisList") or not hasattr(m, "GetShape"):
        return []
    try:
        shp = m.GetShape()
        if shp is None:
            return []
        hyps = list(m.GetHypothesisList(shp) or ())
    except Exception:
        return []
    out = []
    for h in hyps:
        hname = h.GetName() if hasattr(h, "GetName") else type(h).__name__
        if "NETGEN_Parameters" in hname and hasattr(h, "GetMaxSize"):
            try:
                out.append(f"{hname}(max_size={h.GetMaxSize()}, min_size={h.GetMinSize()})")
                continue
            except Exception:
                pass
        out.append(hname)
    return out


def measure_mesh(executor, name: str, *, allow_foreign: bool = True) -> dict:
    st = state(executor)
    info = mesh_of(executor, name, allow_foreign=allow_foreign)
    m = _mesh(st, name, info)
    smesh = st.ns["smesh"]
    out = counts(st, m)
    if info.shape:
        try:
            props = shape_props(executor, info.shape)
            out["shape_area"], out["shape_volume"] = props["area"], props["volume"]
        except (LookupError, ValueError):
            pass
    out["volume"] = round(smesh.GetVolume(m), 4) if out["volumes"] else 0.0
    out["area"] = round(smesh.GetArea(m), 4) if out["faces"] else 0.0
    out["quality"] = {k: q for k in _REPLY_QUALITY if (q := quality(st, m, k))}
    if info.foreign:
        out["shape"] = info.shape or None
        hyps = _describe_hypotheses(m) if info.has_shape else []
        if hyps:
            out["hypotheses"] = hyps
        out["groups"] = {g.GetName(): g.Size() for g in (m.GetGroups() if hasattr(m, "GetGroups") else [])}
        out["group_notes"] = {}
        out["errors"] = ([failure_line(f) for f in failures(st, info, m)]
                         if info.has_shape and hasattr(m, "GetComputeErrors") else [])
        return out
    v = mesh_var(info, name)
    out["groups"] = {g: st.ns[f"{v}_{g}"].Size() for g in info.groups}
    notes = {g: group_note(element, out["groups"][g], out, _areas(executor, st, name, g))
             for g, element in info.groups.items()}
    out["group_notes"] = {g: n for g, n in notes.items() if n}
    out["errors"] = [failure_line(f) for f in failures(st, info, m)]
    return out


_COUNTS = {"NODE": ("nodes", "nodes"), "EDGE": ("edges", "edge elements"),
           "FACE": ("faces", "face elements"), "VOLUME": ("volumes", "volume elements")}


def group_note(element: str, size: int, counts: dict, areas) -> str:
    """Why a group is empty, or a face group's area next to its shape group's."""
    key, kind = _COUNTS.get(element, ("", "elements"))
    if size == 0:
        if key and counts.get(key) == 0:
            return (f"empty: this mesh has no {kind}; group_on_geometry with "
                    "element_type \"node\" groups the nodes on it instead")
        return f"empty: none of this mesh's {kind} lie on its shape group"
    if areas is not None:
        return f"area {areas[0]} of its shape group's {areas[1]}"
    return ""


def _areas(executor, st, name: str, group: str):
    g = st.ns[f"{name}_{group}"]
    if str(g.GetType()) != "FACE" or not g.Size():
        return None
    try:
        shape_area = shape_props(executor, group)["area"]
    except LookupError:
        return None
    return round(st.ns["smesh"].GetArea(g), 4), shape_area


def mesh_status(info: dict, dim) -> dict:
    def bad(detail):
        return {"status": "not_meshed", "detail": detail}
    if info["nodes"] == 0:
        return bad("it is not computed: call compute")
    if info["errors"]:
        return bad("it has meshing errors: " + "; ".join(info["errors"]))
    if dim == 3 and info["volumes"] == 0:
        return bad("it has no volume elements")
    if dim == 2 and info["faces"] == 0:
        return bad("it has no face elements")
    empty = [g for g, n in info["groups"].items() if n == 0]
    if empty:
        notes = info.get("group_notes") or {}
        return bad(", ".join(f"{g} is {notes[g]}" if g in notes else f"{g} is empty"
                             for g in empty))
    if dim == 3 and info.get("shape_volume"):
        off = volume_off(info["volume"], info["shape_volume"])
        if off is not None and off > 0.01:
            return {"status": "misses_check",
                    "detail": f"its volume {info['volume']} is {off:.2%} off the shape's "
                              f"{info['shape_volume']}; the check wants 1% at most"}
    return {"status": "ok"}


_MESH = {"type": "object", "properties": {"mesh": {"type": "string"}}, "required": ["mesh"]}


@tool("evaluate", category="compute",
      description=("The number of elements `mesh` would have, without meshing; null when "
                   "SMESH cannot predict its setup."),
      schema=_MESH)
def tool_evaluate(executor, args: dict):
    mesh_of(executor, args.get("mesh"))
    n = predicted(executor, args["mesh"])
    out = {"ok": True, "records": [], "mesh": args["mesh"], "predicted_elements": n}
    if n is None:
        out["note"] = UNPREDICTED
    return out


@tool("compute", category="compute",
      description=("Build `mesh`. The reply gives the counts per element type, the mesh "
                   "volume or area next to the shape's, the worst quality values, each "
                   "group's size (with why it is empty, or a face group's area next to "
                   "its shape group's), and every part that failed: algorithm, reason, "
                   "its type, centre and size."),
      schema=_MESH)
def tool_compute(executor, args: dict):
    st = state(executor)
    name = args.get("mesh")
    info = mesh_of(executor, name)
    require_shape(info, name)
    if info.setup is None:
        raise ValueError(f"{name} has no setup yet: call mesh_tetra, mesh_hexa, ... first")
    v = mesh_var(info, name)
    m = _mesh(st, name, info)
    n = predicted(executor, name)
    if n is not None and n > MAX_ELEMENTS:
        return {"ok": False, "error": cap_refusal(n, MAX_ELEMENTS)}
    done = bool(m.Compute())
    recs = bind_records(info, name) + [record("Compute", f"{v}.Compute()", recv=v)]
    out = {"ok": True, "records": recs,
           "mesh": name, "computed": done, **measure_mesh(executor, name)}
    if n is None:
        out["note"] = UNPREDICTED + f": computed without the {_spaced(MAX_ELEMENTS)} element limit"
    return out


@tool("mesh_info", category="query",
      description="Counts per element type of `mesh` and of each of its groups.",
      schema=_MESH)
def tool_mesh_info(executor, args: dict):
    return {"ok": True, "records": [], "mesh": args.get("mesh"),
            **measure_mesh(executor, args.get("mesh"), allow_foreign=True)}


@tool("check_quality", category="query",
      description=("The min and max of `criterion` (aspect_ratio, minimum_angle, "
                   "scaled_jacobian, skew, warping, volume, area) over the elements of "
                   "`mesh`, and how many pass `threshold`."),
      schema={"type": "object", "properties": {
          "mesh": {"type": "string"},
          "criterion": {"type": "string", "enum": list(QUALITY)},
          "threshold": {"type": "number"}}, "required": ["mesh", "criterion"]})
def tool_check_quality(executor, args: dict):
    st = state(executor)
    name, criterion = args.get("mesh"), args.get("criterion")
    info = mesh_of(executor, name, allow_foreign=True)
    if criterion not in QUALITY:
        raise ValueError(f"criterion must be one of {', '.join(QUALITY)}")
    m = _mesh(st, name, info)
    q = quality(st, m, criterion)
    if q is None:
        raise ValueError(f"{criterion} does not apply to the elements of {name}")
    out = {"ok": True, "records": [], "mesh": name, "criterion": criterion, **q}
    t = args.get("threshold")
    if t is not None:
        SMESH, smesh = st.ns["SMESH"], st.ns["smesh"]
        f3, f2 = QUALITY[criterion]
        functor, kind = ((f3, SMESH.VOLUME) if f3 and m.NbVolumes() else (f2, SMESH.FACE))
        flt = smesh.GetFilter(kind, getattr(SMESH, functor), SMESH.FT_MoreThan, t)
        out["above_threshold"] = len(m.GetIdsFromFilter(flt))
    return out
