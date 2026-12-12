# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import os

from executor.smesh.setup import HYPOTHESES, _on
from executor.smesh.state import (
    bind_records, group_ref, mesh_of, mesh_var, record, require_shape, run, state, tool)

_FORMATS = {"med": "ExportMED({path!r})", "unv": "ExportUNV({path!r})",
            "stl": "ExportSTL({path!r})", "cgns": "ExportCGNS({path!r})"}
_MESH = {"type": "object", "properties": {"mesh": {"type": "string"}}, "required": ["mesh"]}


@tool("clear_mesh", category="edit",
      description="Remove the elements of `mesh`, keeping its setup.", schema=_MESH)
def tool_clear_mesh(executor, args: dict):
    m = args.get("mesh")
    info = mesh_of(executor, m)
    v = mesh_var(info, m)
    code = f"{v}.Clear()"
    run(state(executor), code)
    recs = bind_records(info, m) + [record("Clear", code, recv=v)]
    return {"ok": True, "records": recs, "mesh": m}


@tool("remove_hypothesis", category="edit",
      description="Remove a sizing rule set with set_hypothesis, local_size or edge_segments.",
      schema={"type": "object", "properties": {
          "mesh": {"type": "string"}, "kind": {"type": "string", "enum": list(HYPOTHESES)},
          "on": {"type": "array", "items": {"type": "string"}}},
          "required": ["mesh", "kind"]})
def tool_remove_hypothesis(executor, args: dict):
    m, kind = args.get("mesh"), args.get("kind")
    info = mesh_of(executor, m)
    require_shape(info, m)
    v = mesh_var(info, m)
    if kind not in HYPOTHESES:
        raise ValueError(f"kind must be one of {', '.join(HYPOTHESES)}")
    method = HYPOTHESES[kind][1]
    lines, refs = [], []
    for g in _on(executor, args.get("on")):
        geom = group_ref(executor, g)[0] if g else f"{v}.GetShape()"
        lines.append(f"for _h in list({v}.GetHypothesisList({geom})):\n"
                     f"    if _h.GetName() == {method!r}:\n"
                     f"        {v}.RemoveHypothesis(_h, {geom})")
        if g:
            refs.append(g)
    code = "\n".join(lines)
    run(state(executor), code)
    recs = bind_records(info, m) + [record("RemoveHypothesis", code, recv=v, refs=refs)]
    return {"ok": True, "records": recs, "mesh": m}


@tool("convert_to_quadratic", category="edit",
      description="Add mid-edge nodes to every element of a computed `mesh`.", schema=_MESH)
def tool_convert_to_quadratic(executor, args: dict):
    m = args.get("mesh")
    info = mesh_of(executor, m)
    v = mesh_var(info, m)
    if state(executor).ns[v].NbNodes() == 0:
        raise ValueError(f"{m} is not computed: call compute first")
    code = f"{v}.ConvertToQuadratic(False)"
    run(state(executor), code)
    recs = bind_records(info, m) + [record("ConvertToQuadratic", code, recv=v)]
    return {"ok": True, "records": recs, "mesh": m}


@tool("export_mesh", category="export",
      description=("Write `mesh` and its groups to a file in the run directory: med, unv, "
                   "stl (faces only) or cgns. The reply gives the path."),
      schema={"type": "object", "properties": {
          "mesh": {"type": "string"}, "format": {"type": "string", "enum": list(_FORMATS)}},
          "required": ["mesh", "format"]})
def tool_export_mesh(executor, args: dict):
    m, fmt = args.get("mesh"), args.get("format")
    info = mesh_of(executor, m)
    v = mesh_var(info, m)
    if fmt not in _FORMATS:
        raise ValueError(f"format must be one of {', '.join(_FORMATS)}")
    run_dir = getattr(executor, "run_dir", None) or os.getcwd()
    os.makedirs(run_dir, exist_ok=True)
    path = os.path.join(run_dir, f"{m}.{fmt}")
    rel = f"{m}.{fmt}"
    run(state(executor), f"{v}.{_FORMATS[fmt].format(path=path)}")
    code = f"{v}.{_FORMATS[fmt].format(path=rel)}"
    rec = record("Export", code, recv=v)
    if info.foreign:
        rec["keep"] = True
    recs = bind_records(info, m) + [rec]
    return {"ok": True, "records": recs, "mesh": m, "path": path,
            "note": f"written to {path}; result.py writes {rel} in the folder it runs from"}


def forget(executor, names: list) -> list:
    st = executor.__dict__.get("smesh_state")
    if st is None:
        return []
    smesh = st.ns["smesh"]
    gone = []
    for name in names:
        if name in st.meshes:
            info = st.meshes[name]
            if info.foreign:
                continue
            v = mesh_var(info, name)
            smesh.RemoveMesh(st.ns[v])
            st.meshes.pop(name)
            # its algorithms, parameters and mesh groups: <mesh>_...
            for var in [k for k in st.ns if k.startswith(f"{v}_")
                        and k not in st.meshes and k not in st.geo_groups]:
                st.ns.pop(var)
            st.ns.pop(v, None)
        elif name in st.geo_groups:
            g = st.geo_groups.pop(name)
            gshape = st.ns.get(name)
            for m, info in st.meshes.items():
                v = mesh_var(info, m)
                mobj = st.ns.get(v)
                if name in info.groups:
                    info.groups.pop(name)
                    gobj = st.ns.pop(f"{v}_{name}", None)
                    if gobj is not None and mobj is not None:
                        mobj.RemoveGroup(gobj)
                if gshape is not None and mobj is not None and (
                        name in info.submeshes or any(k[1] == name for k in info.algos)):
                    try:
                        for h in list(mobj.GetHypothesisList(gshape)):
                            mobj.RemoveHypothesis(h, gshape)
                    except Exception:
                        pass
                info.submeshes.pop(name, None)
                info.local_sizes.pop(name, None)
                for k in [k for k in info.algos if k[1] == name]:
                    info.algos.pop(k, None)
            # A GEOM group's study entry goes with the server's own forget, run first.
            if g.owner == "shaper":
                from executor.shaper.state import forget as shaper_forget
                shaper_forget(executor, [name])
            st.ns.pop(name, None)
        else:
            continue
        gone.append(name)
    return gone


def clear(executor) -> None:
    st = executor.__dict__.get("smesh_state")
    if st is not None:
        for name, info in list(st.meshes.items()):
            if not info.foreign:
                st.ns["smesh"].RemoveMesh(st.ns[mesh_var(info, name)])
    executor.__dict__.pop("smesh_state", None)
