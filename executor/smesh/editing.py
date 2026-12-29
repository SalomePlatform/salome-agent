# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import os

from executor.smesh.setup import HYPOTHESES, _on
from executor.smesh.state import (
    REPUBLISH, bind_records, group_ref, mesh_of, mesh_var, record, require_shape, resolve_mesh,
    run, state, tool)
from executor.study_naming import validate_study_name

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


def _find_mesh_group(st, raw_name: str, mesh_hint: str | None):
    """Return (mesh_key, group_key, group_var_or_None) if `raw_name` names a mesh group."""
    meshes = [mesh_hint] if mesh_hint else list(st.meshes)
    hits = []
    for m in meshes:
        info = st.meshes.get(m)
        if info is None:
            continue
        v = mesh_var(info, m)
        for gkey in info.groups:
            gvar = f"{v}_{gkey}" if f"{v}_{gkey}" in st.ns else None
            disp = st.display_names.get(gvar, gkey) if gvar else gkey
            if raw_name in (gkey, disp) or (gvar and raw_name == gvar):
                hits.append((m, gkey, gvar))
    if len(hits) > 1:
        names = ", ".join(m for m, _, _ in hits)
        raise ValueError(f"mesh group {raw_name!r} exists on several meshes ({names}); "
                         "pass `mesh` to pick one")
    return hits[0] if hits else None


def _rename_mesh_group(st, hit: tuple, new_name: str) -> dict:
    m, gkey, gvar = hit
    info = st.meshes[m]
    v = mesh_var(info, m)
    old_display = st.display_names.get(gvar, gkey) if gvar else gkey
    if gvar is not None:
        code = f"{gvar}.SetName({new_name!r})\nsmesh.SetName({gvar}, {new_name!r})"
    else:
        code = (f"for _g in {v}.GetGroups():\n"
                f"    if _g.GetName() == {old_display!r}:\n"
                f"        _g.SetName({new_name!r})\n"
                f"        smesh.SetName(_g, {new_name!r})\n"
                f"        break")
    run(st, code)
    if gvar is not None:
        st.display_names[gvar] = new_name
    else:
        info.groups[new_name] = info.groups.pop(gkey, "")
    return _renamed_in_mesh(info, m, code, gvar or new_name, old_display, new_name)


def _rename_submesh(st, m: str, raw_name: str, new_name: str) -> dict:
    info = st.meshes[m]
    v = mesh_var(info, m)
    code = (f"for _s in {v}.GetMesh().GetSubMeshes():\n"
            f"    _o = salome.myStudy.FindObjectID(salome.ObjectToID(_s))\n"
            f"    if _o is not None and _o.GetName() == {raw_name!r}:\n"
            f"        smesh.SetName(_s, {new_name!r})\n"
            f"        break")
    run(st, code)
    return _renamed_in_mesh(info, m, code, new_name, raw_name, new_name)


def _submesh_names(st, m: str) -> list[str]:
    salome = st.ns["salome"]
    sobjs = [salome.myStudy.FindObjectID(salome.ObjectToID(s))
             for s in st.ns[mesh_var(st.meshes[m], m)].GetMesh().GetSubMeshes()]
    return [o.GetName() for o in sobjs if o is not None]


def _renamed_in_mesh(info, m: str, code: str, name: str, old_name: str, new_name: str) -> dict:
    rec = record("SetName", code, recv=mesh_var(info, m))
    if info.foreign:
        rec["keep"] = True
    return {"ok": True, "records": bind_records(info, m) + [rec], "name": name, "mesh": m,
            "old_name": old_name, "new_name": new_name, "foreign": info.foreign}


def _check_smesh_collision(executor, new_name: str, current_key: str) -> None:
    st = state(executor)
    for other, info in st.meshes.items():
        if other != current_key and new_name in (other, st.display_names.get(other, other)):
            raise ValueError(f"a mesh named {new_name!r} already exists")
    salome = (getattr(executor, "namespace", None) or {}).get("salome")
    study = getattr(salome, "myStudy", None) if salome is not None else None
    if study is not None and hasattr(study, "FindObjectByName"):
        cur_info = st.meshes.get(current_key)
        cur_disp = st.display_names.get(current_key, current_key) if cur_info else current_key
        if new_name != cur_disp:
            for existing in study.FindObjectByName(new_name, "SMESH"):
                live = existing.GetAllAttributes() if hasattr(existing, "GetAllAttributes") else True
                if live:
                    raise ValueError(f"an object named {new_name!r} already exists in SMESH")


@tool("rename_object", category="edit",
      description=("Rename a mesh, mesh group, sub-mesh or geometry group (session-built or pre-existing) "
                   "in the SALOME Object Browser. Session handles still work in later calls. "
                   "Pass `mesh` to rename a sub-mesh, or a mesh group on a specific mesh."),
      schema={"type": "object", "properties": {
          "name": {"type": "string", "description": "published handle or current name"},
          "new_name": {"type": "string", "description": "new name in the Object Browser"},
          "mesh": {"type": "string", "description": "the mesh holding the sub-mesh or mesh group"}},
          "required": ["name", "new_name"]})
def tool_rename_object(executor, args: dict):
    st = state(executor)
    raw_name = args.get("name")
    new_name = validate_study_name(args.get("new_name"))
    mesh_hint = args.get("mesh")

    # 1. Mesh group or sub-mesh of `mesh` (attaches foreign mesh if needed)
    if mesh_hint is not None:
        mesh_of(executor, mesh_hint)
        mkey = resolve_mesh(executor, mesh_hint) or mesh_hint
        hit = _find_mesh_group(st, raw_name, mkey)
        if hit is not None:
            return _rename_mesh_group(st, hit, new_name)
        count = _submesh_names(st, mkey).count(raw_name)
        if count > 1:
            raise ValueError(f"{mesh_hint} has {count} sub-meshes named {raw_name!r}; "
                             "rename them in SALOME")
        if count == 0:
            raise ValueError(f"no mesh group or sub-mesh named {raw_name!r} on {mesh_hint}")
        return _rename_submesh(st, mkey, raw_name, new_name)

    # 2. Mesh (session-built or pre-existing SMESH mesh in the study)
    mkey = resolve_mesh(executor, raw_name)
    info = st.meshes.get(mkey) if mkey is not None else None
    if info is None:
        try:
            info = mesh_of(executor, raw_name)
            mkey = resolve_mesh(executor, raw_name) or raw_name
        except ValueError:
            info = None
    if info is not None:
        _check_smesh_collision(executor, new_name, mkey)
        v = mesh_var(info, mkey)
        old_display = st.display_names.get(mkey, mkey)
        code = f"smesh.SetName({v}.GetMesh(), {new_name!r})"
        run(st, code)
        rec = record("SetName", code, recv=v)
        if info.foreign:
            rec["keep"] = True
            recs = bind_records(info, mkey) + [rec]
            if new_name != mkey:
                st.meshes[new_name] = st.meshes.pop(mkey)
            return {"ok": True, "records": recs, "name": new_name,
                    "old_name": old_display, "new_name": new_name, "foreign": True}
        st.display_names[mkey] = new_name
        if isinstance(getattr(executor, "study_names", None), dict):
            executor.study_names[mkey] = new_name
        return {"ok": True, "records": [rec], "name": mkey,
                "old_name": old_display, "new_name": new_name, "foreign": False}

    # 3. Unambiguous mesh group across loaded meshes
    hit = _find_mesh_group(st, raw_name, None)
    if hit is not None:
        return _rename_mesh_group(st, hit, new_name)

    # 4. Geometry group created in SMESH
    gvar = raw_name if raw_name in st.geo_groups else next(
        (k for k, d in st.display_names.items() if d == raw_name and k in st.geo_groups), None)
    if gvar is not None:
        g = st.geo_groups[gvar]
        old_display = st.display_names.get(gvar, gvar)
        if g.owner == "shaper":
            from executor.shaper.queries import tool_rename_object as shaper_rename
            r = shaper_rename(executor, {"name": gvar, "new_name": new_name})
            if not r.get("ok"):
                return r
            rec = dict(r["records"][-1])
            rec["code"] = rec["code"] + "\n" + REPUBLISH
            st.display_names[gvar] = new_name
            return {"ok": True, "records": [rec], "name": gvar,
                    "old_name": old_display, "new_name": new_name, "foreign": False}
        code = (f"salome.myStudy.NewBuilder().SetName("
                f"salome.myStudy.FindObjectID(salome.ObjectToID({gvar})), {new_name!r})")
        run(st, code)
        st.display_names[gvar] = new_name
        return {"ok": True, "records": [record("SetName", code, recv=gvar)],
                "name": gvar, "old_name": old_display, "new_name": new_name, "foreign": False}

    known = sorted([*st.meshes, *st.geo_groups])
    raise ValueError(f"no SMESH mesh or group named {raw_name!r}; known: "
                     f"{', '.join(known) or 'none'}")


def forget(executor, names: list) -> list:
    st = executor.__dict__.get("smesh_state")
    if st is None:
        return []
    smesh = st.ns["smesh"]
    study_names = getattr(executor, "study_names", None)
    gone = []
    for name in names:
        mvar = resolve_mesh(executor, name)
        gvar = name if name in st.geo_groups else next(
            (k for k, d in st.display_names.items() if d == name and k in st.geo_groups), None)
        if mvar is not None:
            info = st.meshes[mvar]
            if info.foreign:
                continue
            v = mesh_var(info, mvar)
            smesh.RemoveMesh(st.ns[v])
            st.meshes.pop(mvar)
            st.display_names.pop(mvar, None)
            if isinstance(study_names, dict):
                study_names.pop(mvar, None)
            # its algorithms, parameters and mesh groups: <mesh>_...
            for var in [k for k in st.ns if k.startswith(f"{v}_")
                        and k not in st.meshes and k not in st.geo_groups]:
                st.ns.pop(var)
                st.display_names.pop(var, None)
            st.ns.pop(v, None)
        elif gvar is not None:
            g = st.geo_groups.pop(gvar)
            renamed = st.display_names.pop(gvar, None)
            gshape = st.ns.get(gvar)
            for m, info in st.meshes.items():
                v = mesh_var(info, m)
                mobj = st.ns.get(v)
                if gvar in info.groups:
                    info.groups.pop(gvar)
                    gobj = st.ns.pop(f"{v}_{gvar}", None)
                    st.display_names.pop(f"{v}_{gvar}", None)
                    if gobj is not None and mobj is not None:
                        mobj.RemoveGroup(gobj)
                if gshape is not None and mobj is not None and (
                        gvar in info.submeshes or any(k[1] == gvar for k in info.algos)):
                    try:
                        for h in list(mobj.GetHypothesisList(gshape)):
                            mobj.RemoveHypothesis(h, gshape)
                    except Exception:
                        pass
                info.submeshes.pop(gvar, None)
                info.local_sizes.pop(gvar, None)
                for k in [k for k in info.algos if k[1] == gvar]:
                    info.algos.pop(k, None)
            # A GEOM group's study entry goes with the server's own forget, run
            # first, unless a rename hid it from there.
            if g.owner == "shaper":
                from executor.shaper.state import forget as shaper_forget
                shaper_forget(executor, [gvar])
            elif renamed and gshape is not None:
                salome = st.ns["salome"]
                sobj = salome.myStudy.FindObjectID(salome.ObjectToID(gshape))
                if sobj is not None and sobj.GetAllAttributes():
                    salome.myStudy.NewBuilder().RemoveObjectWithChildren(sobj)
            st.ns.pop(gvar, None)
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
