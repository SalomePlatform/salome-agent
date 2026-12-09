# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from executor.smesh.setup import RESET_CODE, _on, _pos
from executor.smesh.state import (
    bind_records, group_ref, mesh_of, mesh_var, record, require_shape, run, state, tool)

_MESH = {"mesh": {"type": "string"}}
_ON = {"type": "array", "items": {"type": "string"}}


_CLEAR_1D_SIZING = (
    "for _h in list({m}.GetHypothesisList({gexpr})):\n"
    "    if _h.GetName() in ('LocalLength', 'NumberOfSegments'):\n"
    "        {m}.RemoveHypothesis(_h, {gexpr})"
)


def local_size_code(netgen, m, group, gexpr, size) -> str:
    if netgen:
        return f"{netgen}.SetLocalSizeOnShape({gexpr}, {size!r})"
    var = f"{m}_a1_{group}"
    return f"{var} = {m}.Segment(geom={gexpr})\n{var}.LocalLength({size!r})"


def edge_segments_code(var, m, gexpr, args) -> str:
    if (args.get("count") is None) == (args.get("length") is None):
        raise ValueError("give either count or length")
    lines = [f"{var} = {m}.Segment(geom={gexpr})"]
    if args.get("count") is not None:
        n = args["count"]
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"count must be a whole number >= 1, got {n!r}")
        ratio = _pos(args, "ratio", False)
        lines.append(f"{var}.NumberOfSegments({n}{'' if ratio is None else f', {ratio!r}'})")
    else:
        lines.append(f"{var}.LocalLength({_pos(args, 'length')!r})")
    if args.get("propagate"):
        lines.append(f"{var}.Propagation()")
    return "\n".join(lines)


def viscous_code(algo_var, dim, args, face_exprs) -> str:
    if args.get("faces_are") not in ("with_layers", "without_layers"):
        raise ValueError("faces_are must be with_layers or without_layers")
    n = args.get("layers")
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError(f"layers must be a whole number >= 1, got {n!r}")
    ids = " + ".join(f"_ids({e})" for e in face_exprs) or "[]"
    method = "ViscousLayers" if dim == 3 else "ViscousLayers2D"
    return (f"{algo_var}.{method}({_pos(args, 'thickness')!r}, {n}, "
            f"{_pos(args, 'stretch')!r}, {ids}, {args['faces_are'] == 'without_layers'})")


@tool("local_size", category="local",
      description="Element size `size` on the named groups in `on`, different from the mesh's own.",
      schema={"type": "object", "properties": {**_MESH, "on": _ON, "size": {"type": "number"}},
              "required": ["mesh", "on", "size"]})
def tool_local_size(executor, args: dict):
    m = args.get("mesh")
    info = mesh_of(executor, m)
    require_shape(info, m)
    if info.setup is None:
        raise ValueError(f"{m} has no setup yet: call mesh_tetra, mesh_hexa, ... first")
    v = mesh_var(info, m)
    size = _pos(args, "size")
    need_ng = bool(info.netgen)
    lines, refs = [], []
    for g in _on(executor, args.get("on")):
        gexpr = group_ref(executor, g)[0]
        if not info.netgen and (info.foreign or g in info.submeshes):
            lines.append(_CLEAR_1D_SIZING.format(m=v, gexpr=gexpr))
        lines.append(local_size_code(info.netgen, v, g, gexpr, size))
        if info.netgen:
            info.local_sizes[g] = size
        else:
            info.submeshes[g] = f"{v}_a1_{g}"
            info.algos[(1, g)] = f"{v}_a1_{g}"
        refs.append(g)
    code = "\n".join(lines)
    run(state(executor), code)
    recs = bind_records(info, m, need_netgen=need_ng) + [record("local_size", code, recv=v, refs=refs)]
    return {"ok": True, "records": recs, "mesh": m}


@tool("edge_segments", category="local",
      description=("Cut the edges in `on` into `count` segments (or pieces of `length`); "
                   "`ratio` grades them from one end; `propagate` carries the same cut to "
                   "the opposite edges of four-sided faces."),
      schema={"type": "object", "properties": {
          **_MESH, "on": _ON, "count": {"type": "integer"}, "length": {"type": "number"},
          "ratio": {"type": "number"}, "propagate": {"type": "boolean"}},
          "required": ["mesh", "on"]})
def tool_edge_segments(executor, args: dict):
    m = args.get("mesh")
    info = mesh_of(executor, m)
    require_shape(info, m)
    v = mesh_var(info, m)
    lines, refs = [], []
    for g in _on(executor, args.get("on")):
        gexpr = group_ref(executor, g)[0]
        if info.foreign or g in info.submeshes:
            lines.append(_CLEAR_1D_SIZING.format(m=v, gexpr=gexpr))
        var = f"{v}_a1_{g}"
        lines.append(edge_segments_code(var, v, gexpr, args))
        info.submeshes[g] = var
        info.algos[(1, g)] = var
        refs.append(g)
    code = "\n".join(lines)
    run(state(executor), code)
    recs = bind_records(info, m) + [record("edge_segments", code, recv=v, refs=refs)]
    return {"ok": True, "records": recs, "mesh": m}


# NETGEN 1D-2D-3D takes no viscous layers: on a mesh_tetra mesh the 3D part is
# split into NETGEN 1D-2D on the faces and NETGEN 3D in the volume first.
# The face parameters are copied from the tetra setup's, value by value.
_SPLIT_TETRA = ("{m}.RemoveHypothesis({m}_a3)\n"
                "{m}_a2 = {m}.Triangle(algo=smeshBuilder.NETGEN_1D2D)\n"
                "{m}_netgen2 = {m}_a2.Parameters()\n"
                "{m}_netgen2.SetMaxSize({max!r})\n"
                "{m}_netgen2.SetMinSize({min!r})\n"
                "{m}_netgen2.SetFineness({fineness!r})\n"
                "{m}_netgen2.SetGrowthRate({growth!r})\n"
                "{m}_a3 = {m}.Tetrahedron(algo=smeshBuilder.NETGEN_3D)")


@tool("viscous_layers", category="local",
      description=("`layers` thin layers of total `thickness`, each `stretch` times the one "
                   "before, along walls. `faces_are` says whether `faces` are the walls "
                   "that get layers or the ones left without (inlets, outlets)."),
      schema={"type": "object", "properties": {
          **_MESH, "thickness": {"type": "number"}, "layers": {"type": "integer"},
          "stretch": {"type": "number"}, "faces": _ON,
          "faces_are": {"type": "string", "enum": ["with_layers", "without_layers"]}},
          "required": ["mesh", "thickness", "layers", "stretch", "faces", "faces_are"]})
def tool_viscous_layers(executor, args: dict):
    m = args.get("mesh")
    info = mesh_of(executor, m)
    require_shape(info, m)
    if info.dim not in (2, 3):
        raise ValueError(f"{m} has no setup yet: call mesh_tetra, mesh_surface, ... first")
    v = mesh_var(info, m)
    groups = _on(executor, args.get("faces"))
    lines = []
    if info.setup == "mesh_tetra" and (2, None) not in info.algos and info.netgen:
        st = state(executor)
        p = st.ns[info.netgen]
        if info.foreign and f"{v}_a3" not in st.ns:
            split = (RESET_CODE.format(m=v) + "\n"
                     + "\n".join(_SPLIT_TETRA.splitlines()[1:]).format(
                         m=v, max=p.GetMaxSize(), min=p.GetMinSize(),
                         fineness=p.GetFineness(), growth=p.GetGrowthRate()))
        else:
            split = _SPLIT_TETRA.format(m=v, max=p.GetMaxSize(), min=p.GetMinSize(),
                                        fineness=p.GetFineness(), growth=p.GetGrowthRate())
        lines.append(split)
        info.algos[(2, None)] = f"{v}_a2"
        info.algos[(3, None)] = f"{v}_a3"
        info.netgen = f"{v}_netgen2"
        info.netgen_hyp_name = None
        info.netgen_bound_emitted = True
    algo = info.algos.get((info.dim, None))
    if algo is None:
        raise ValueError(f"{m} has no dimension-{info.dim} algorithm to carry the layers")
    lines.append(viscous_code(algo, info.dim, args, [group_ref(executor, g)[0] for g in groups]))
    code = "\n".join(lines)
    run(state(executor), code)
    recs = bind_records(info, m) + [record("viscous_layers", code, recv=v, refs=groups)]
    return {"ok": True, "records": recs, "mesh": m}


@tool("set_submesh_order", category="local",
      description="Which local setup wins where two meet: names in priority order.",
      schema={"type": "object", "properties": {**_MESH, "order": _ON},
              "required": ["mesh", "order"]})
def tool_set_submesh_order(executor, args: dict):
    m = args.get("mesh")
    info = mesh_of(executor, m)
    require_shape(info, m)
    v = mesh_var(info, m)
    order = args.get("order") or []
    missing = [g for g in order if g not in info.submeshes]
    if len(order) < 2 or missing:
        raise ValueError(f"order needs two or more of {m}'s local setups: "
                         f"{', '.join(info.submeshes) or 'none yet'}")
    subs = ", ".join(f"{info.submeshes[g]}.GetSubMesh()" for g in order)
    code = f"{v}.SetMeshOrder([[{subs}]])"
    run(state(executor), code)
    recs = bind_records(info, m) + [record("set_submesh_order", code, recv=v)]
    return {"ok": True, "records": recs, "mesh": m}
