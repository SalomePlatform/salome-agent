# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""The run's meshes, the named geometry groups they use, and what every SMESH
tool shares: resolving names, running SMESH code, recording it.

Every change is made by executing the same source line that goes into
result.py, so the live study and the generated script cannot drift."""
import json
import keyword
import re

from executor.geom.helpers import _next_name
from executor.code_guard import check
from executor.registry import ToolRegistry
from executor.shaper.state import record  # noqa: F401 — the record format is shared

registry = ToolRegistry(valid_categories={
    "setup", "naming", "local", "group", "compute", "edit", "export", "query"})
tool = registry.tool

MAX_ELEMENTS = 1_000_000
COMPUTE_TIMEOUT_S = 600

_INIT = '''try:
    from salome.kernel import SMESH, StdMeshers
except ImportError:
    import SMESH, StdMeshers
'''

_HELPERS = '''def _shaper_shape(name):
    sos = salome.myStudy.FindObjectByName(name, "SHAPERSTUDY")
    if not sos:
        raise LookupError(f"no SHAPER result {name!r} in the study")
    return sos[-1].GetObject()


def _ids(group):
    return list(group.GetSubShapeIndices())
'''

PREAMBLE = ("from salome.smesh import smeshBuilder\nsmesh = smeshBuilder.New()\n"
            + _INIT + _HELPERS)

# A SHAPER group made inside a SMESH stage: SMESH only sees it once published.
REPUBLISH = "model.end()\nmodel.publishToShaperStudy()\nmodel.begin()"


class GeoGroup:
    def __init__(self, shape: str, owner: str, sub_type: str, ids: tuple = ()):
        self.shape, self.owner, self.sub_type = shape, owner, sub_type
        self.ids = ids


class MeshInfo:
    def __init__(self, shape: str, owner: str, *, foreign: bool = False, mesh_obj=None,
                 var: str = "", has_shape: bool = True, initial_name: str = ""):
        self.shape, self.owner = shape, owner
        self.foreign = foreign
        self.mesh_obj = mesh_obj
        self.var = var
        self.has_shape = has_shape
        self.initial_name = initial_name
        self.netgen_hyp_name: str | None = None
        self.existing_hypotheses: list[str] = []
        self.dim: int | None = None
        self.setup: str | None = None
        # var of the NETGEN parameters when a NETGEN preset meshes it
        self.netgen: str | None = None
        # (dimension, group or None) -> algorithm var
        self.algos: dict = {}
        # group -> algorithm var of its local setup (sub-mesh)
        self.submeshes: dict = {}
        # mesh group name -> element type ("FACE", "EDGE", ...)
        self.groups: dict = {}
        # group -> local size set on the NETGEN parameters (local_size)
        self.local_sizes: dict = {}
        # how to count a preset SMESH's Evaluate() cannot: ("grid", step) or ("layers", n)
        self.count_rule: tuple | None = None


class SmeshState:
    def __init__(self, ns: dict):
        self.ns = ns
        self.meshes: dict[str, MeshInfo] = {}
        self.geo_groups: dict[str, GeoGroup] = {}
        # owned handle -> current Object Browser display name (when renamed)
        self.display_names: dict[str, str] = {}


def state(executor) -> SmeshState:
    st = executor.__dict__.get("smesh_state")
    if st is None:
        from salome.smesh import smeshBuilder
        ns = {"salome": executor.namespace["salome"], "smesh": executor.namespace["smesh"],
              "smeshBuilder": smeshBuilder, "geompy": executor.namespace["geompy"],
              "find_object": executor.namespace["find_object"]}
        exec(_INIT + _HELPERS, ns)
        st = executor.__dict__["smesh_state"] = SmeshState(ns)
    return st


def _shaper(executor):
    return executor.__dict__.get("shaper_state")


def _study_lookup(executor, name: str, components: tuple[str, ...]):
    salome = (getattr(executor, "namespace", None) or {}).get("salome")
    if salome is None or not hasattr(getattr(salome, "myStudy", None), "FindObjectByName"):
        return None
    from agent_server.backend import resolve_study_object
    try:
        return resolve_study_object(executor, name, components)
    except LookupError:
        return None


def _shaper_resolve(sh, name: str) -> tuple[str | None, str | None]:
    if sh is None or not isinstance(name, str):
        return None, None
    dnames = getattr(sh, "display_names", None) or {}
    if name in sh.objects:
        return name, dnames.get(name, name)
    for var, disp in dnames.items():
        if disp == name and var in sh.objects:
            return var, disp
    return None, None


def _geom_resolve(executor, name: str) -> str | None:
    if not isinstance(name, str):
        return None
    if name in executor.geom_bindings:
        return name
    snames = getattr(executor, "study_names", None) or {}
    for var, disp in snames.items():
        if disp == name and var in executor.geom_bindings:
            return var
    return None


def canonical_shape(executor, name):
    if not isinstance(name, str):
        return name
    st = state(executor)
    if name in st.geo_groups:
        return name
    for var, disp in st.display_names.items():
        if disp == name and var in st.geo_groups:
            return var
    var, _ = _shaper_resolve(_shaper(executor), name)
    if var is not None:
        return var
    gvar = _geom_resolve(executor, name)
    if gvar is not None:
        return gvar
    return name


def resolve_mesh(executor, name) -> str | None:
    st = state(executor)
    if not isinstance(name, str):
        return None
    if name in st.meshes:
        return name
    for var, disp in st.display_names.items():
        if disp == name and var in st.meshes:
            return var
    return None


def shape_ref(executor, name) -> tuple:
    st = state(executor)
    if not isinstance(name, str):
        raise ValueError(f"shape must be one published name, got {name!r}")
    canon = canonical_shape(executor, name)
    if canon in st.geo_groups:
        return group_ref(executor, canon)[0], st.geo_groups[canon].owner
    sh = _shaper(executor)
    var, disp = _shaper_resolve(sh, name)
    if var is not None:
        return f"_shaper_shape({json.dumps(disp)})", "shaper"
    gvar = _geom_resolve(executor, name)
    if gvar is not None:
        st.ns[gvar] = executor.geom_bindings[gvar]
        return gvar, "geom"
    found = _study_lookup(executor, name, ("SHAPERSTUDY", "GEOM"))
    if found is not None:
        _, comp = found
        if comp == "SHAPERSTUDY":
            return f"_shaper_shape({json.dumps(name)})", "shaper_study"
        if "find_object" not in st.ns and "find_object" in executor.namespace:
            st.ns["find_object"] = executor.namespace["find_object"]
        return f'find_object({json.dumps(name)}, "GEOM")', "geom_study"
    try:
        from executor.shaper.state import ensure_object, model
        if ensure_object(executor, name):
            model().publishToShaperStudy()
            return f"_shaper_shape({json.dumps(name)})", "shaper_study"
    except Exception:
        pass
    known = sorted([*((sh.objects if sh else {})), *executor.geom_bindings, *st.geo_groups])
    raise ValueError(f"no published shape or group named {name!r}; published: "
                     f"{', '.join(known) or 'none'}")


def group_ref(executor, name) -> tuple:
    st = state(executor)
    canon = canonical_shape(executor, name)
    g = st.geo_groups.get(canon)
    sh = _shaper(executor)
    if g is None:
        if sh is not None and canon in getattr(sh, "groups", {}):
            g = st.geo_groups[canon] = GeoGroup(sh.groups[canon], "shaper", "")
        else:
            found = _study_lookup(executor, name, ("SHAPERSTUDY", "GEOM"))
            if found is not None:
                _, comp = found
                if comp == "SHAPERSTUDY":
                    return f"_shaper_shape({json.dumps(name)})", GeoGroup("", "shaper_study", "")
                if "find_object" not in st.ns and "find_object" in executor.namespace:
                    st.ns["find_object"] = executor.namespace["find_object"]
                return f'find_object({json.dumps(name)}, "GEOM")', GeoGroup("", "geom_study", "")
            raise ValueError(f"no named group {name!r}; name faces or edges with "
                             "name_subshapes first")
    if g.owner == "shaper":
        dnames = getattr(sh, "display_names", None) or {}
        disp = dnames.get(canon, st.display_names.get(canon, canon))
        return f"_shaper_shape({json.dumps(disp)})", g
    return canon, g


_RESERVED_VARS = frozenset({
    "salome", "smesh", "smeshBuilder", "geompy", "find_object",
    "SMESH", "StdMeshers", "_shaper_shape", "_ids",
})
_3D_ALGOS = frozenset({
    "NETGEN_2D3D", "NETGEN_3D", "Hexa_3D", "Prism_3D", "RadialPrism_3D",
    "Cartesian_3D", "Polyhedron_3D", "GHS3D_3D", "MG-Tetra", "MG-Hexa",
})
_2D_ALGOS = frozenset({
    "NETGEN_2D", "NETGEN_1D2D", "Quadrangle_2D", "Polygon_2D",
    "MEFISTO_2D", "RadialQuadrangle_1D2D", "MG-CADSurf",
})
_1D_ALGOS = frozenset({"Regular_1D", "CompositeSegment_1D", "UseExisting_1D"})


def _safe_mesh_var(name: str, existing: set[str]) -> str:
    if (name.isidentifier() and not keyword.iskeyword(name)
            and name not in _RESERVED_VARS and name not in existing):
        return name
    stem = re.sub(r"\W+", "_", name).strip("_") or "mesh"
    cand = f"_mesh_{stem}"
    i = 2
    while cand in existing or cand in _RESERVED_VARS:
        cand = f"_mesh_{stem}_{i}"
        i += 1
    return cand


def mesh_var(info: MeshInfo, name: str) -> str:
    return info.var or name


def require_shape(info: MeshInfo, name: str) -> None:
    if not info.has_shape:
        raise ValueError(
            f"{name} has no underlying geometry (e.g. imported from a file); "
            "only inspection, clear_mesh, convert_to_quadratic, and export_mesh are supported")


def bind_records(info: MeshInfo, name: str, *, need_netgen: bool = False) -> list[dict]:
    """Return result.py binding records for a foreign mesh (and its existing
    NETGEN parameters hypothesis, if used before a preset replaces it).
    Emitted on every mutating call so edit_arg / delete_node never drops the
    binding; codegen deduplicates them across the script."""
    recs: list[dict] = []
    if not info.foreign:
        return recs
    var = mesh_var(info, name)
    lookup_name = info.initial_name or name
    code = f'{var} = smesh.Mesh(find_object({json.dumps(lookup_name)}, "SMESH"))'
    rec = record("AttachMesh", code, recv=var)
    if var != name or lookup_name != name:
        rec["keep"] = True
    recs.append(rec)
    if need_netgen and info.netgen and info.netgen_hyp_name:
        code = (f"{info.netgen} = next(h for h in {var}.GetHypothesisList({var}.GetShape()) "
                f"if h.GetName() == {info.netgen_hyp_name!r})")
        recs.append(record("AttachNetgen", code, recv=var))
    return recs


def _resolve_shape_meta(st: SmeshState, shp) -> tuple[str, str]:
    salome = st.ns.get("salome")
    if salome is None or shp is None:
        return "", "smesh_study"
    try:
        orb = getattr(salome, "orb", None)
        study = getattr(salome, "myStudy", None)
        if orb is None or study is None or not hasattr(study, "FindObjectIOR"):
            return "", "smesh_study"
        so = study.FindObjectIOR(orb.object_to_string(shp))
        if so is None:
            return "", "smesh_study"
        sname = so.GetName() or ""
        comp = ""
        try:
            fcomp = so.GetFatherComponent()
            cobj = fcomp.GetObject() if fcomp is not None else None
            comp = cobj.ComponentDataType() if hasattr(cobj, "ComponentDataType") else ""
        except Exception:
            comp = ""
        owner = ("shaper_study" if comp == "SHAPERSTUDY" else
                 "geom_study" if comp == "GEOM" else "smesh_study")
        return sname, owner
    except Exception:
        return "", "smesh_study"


def _attach_foreign_mesh(st: SmeshState, name: str, sobj) -> MeshInfo:
    m = st.ns["smesh"].Mesh(sobj.GetObject())
    var = _safe_mesh_var(name, set(st.ns))
    st.ns[var] = m

    has_shape = bool(m.HasShapeToMesh()) if hasattr(m, "HasShapeToMesh") else True
    shp = m.GetShape() if (has_shape and hasattr(m, "GetShape")) else None
    if shp is None:
        has_shape = False
    shape_name, owner = _resolve_shape_meta(st, shp) if has_shape else ("", "smesh_study")

    info = MeshInfo(shape_name, owner, foreign=True, mesh_obj=m, var=var, has_shape=has_shape,
                    initial_name=name)

    has_3d = has_2d = has_1d = False
    is_netgen_2d3d = is_netgen_2d = False
    netgen_h = None
    netgen_h_name = None
    if shp is not None and hasattr(m, "GetHypothesisList"):
        try:
            hyps = list(m.GetHypothesisList(shp) or ())
        except Exception:
            hyps = []
        for h in hyps:
            hname = h.GetName() if hasattr(h, "GetName") else type(h).__name__
            info.existing_hypotheses.append(hname)
            if hname in _3D_ALGOS:
                has_3d = True
            elif hname in _2D_ALGOS:
                has_2d = True
            elif hname in _1D_ALGOS:
                has_1d = True
            if hname == "NETGEN_2D3D":
                is_netgen_2d3d = True
            elif hname in ("NETGEN_2D", "NETGEN_1D2D"):
                is_netgen_2d = True
            if "NETGEN_Parameters" in hname and hasattr(h, "SetLocalSizeOnShape"):
                netgen_h = h
                netgen_h_name = hname
        if info.existing_hypotheses:
            info.setup = ("mesh_tetra" if is_netgen_2d3d else
                          "mesh_surface" if is_netgen_2d else "foreign")
        if netgen_h is not None:
            ng_var = f"{var}_netgen"
            st.ns[ng_var] = netgen_h
            info.netgen = ng_var
            info.netgen_hyp_name = netgen_h_name

    if has_3d or (hasattr(m, "NbVolumes") and m.NbVolumes() > 0):
        info.dim = 3
    elif has_2d or (hasattr(m, "NbFaces") and m.NbFaces() > 0):
        info.dim = 2
    elif has_1d or (hasattr(m, "NbEdges") and m.NbEdges() > 0):
        info.dim = 1

    if hasattr(m, "GetGroups"):
        try:
            for g in m.GetGroups() or ():
                gname = g.GetName()
                gtype = str(g.GetType()) if hasattr(g, "GetType") else ""
                info.groups[gname] = gtype
        except Exception:
            pass

    st.meshes[name] = info
    return info


def _corba_alive(obj) -> bool:
    if obj is None:
        return True
    try:
        raw = obj.GetMesh() if hasattr(obj, "GetMesh") else obj
        if hasattr(raw, "_non_existent"):
            return not raw._non_existent()
    except Exception:
        return False
    return True


def _mesh_alive(st: SmeshState, name: str, info: MeshInfo) -> bool:
    mobj = info.mesh_obj if info.mesh_obj is not None else st.ns.get(mesh_var(info, name))
    if mobj is None:
        return True
    if not _corba_alive(mobj):
        return False
    if info.foreign and hasattr(mobj, "NbNodes"):
        try:
            mobj.NbNodes()
        except Exception:
            return False
    return True


def evict_stale(executor) -> None:
    """Drop cached SMESH meshes and geometry groups whose CORBA handles no
    longer exist (e.g. after File -> New study in the SALOME GUI)."""
    st = executor.__dict__.get("smesh_state")
    if st is None:
        return
    study_names = getattr(executor, "study_names", None)
    for name, info in list(st.meshes.items()):
        if not _mesh_alive(st, name, info):
            st.meshes.pop(name, None)
            st.display_names.pop(name, None)
            if isinstance(study_names, dict):
                study_names.pop(name, None)
            st.ns.pop(mesh_var(info, name), None)
            if info.netgen:
                st.ns.pop(info.netgen, None)
    for gname in list(st.geo_groups):
        if not _corba_alive(st.ns.get(gname)):
            st.geo_groups.pop(gname, None)
            st.display_names.pop(gname, None)
            st.ns.pop(gname, None)


def mesh_of(executor, name, *, allow_foreign: bool = True) -> MeshInfo:
    st = state(executor)
    key = resolve_mesh(executor, name)
    m = st.meshes.get(key) if key is not None else None
    if m is not None and not _mesh_alive(st, key, m):
        st.meshes.pop(key, None)
        st.display_names.pop(key, None)
        st.ns.pop(mesh_var(m, key), None)
        if m.netgen:
            st.ns.pop(m.netgen, None)
        m = None
    if m is not None:
        if not allow_foreign and m.foreign:
            raise ValueError(f"{name} is an existing mesh not built in this session")
        return m
    if isinstance(name, str):
        found = _study_lookup(executor, name, ("SMESH",))
        if found is not None:
            if not allow_foreign:
                raise ValueError(
                    f"{name} is an existing mesh not built in this session")
            return _attach_foreign_mesh(st, name, found[0])
    raise ValueError(f"no mesh named {name!r}; make one with create_mesh")


def run(st: SmeshState, code: str) -> None:
    check(code, st.ns)
    exec(code, st.ns)


def evaluate(st: SmeshState, expr: str):
    check(expr, st.ns, "eval")
    return eval(expr, st.ns)


def new_name(executor, prefix: str) -> str:
    return _next_name(executor, prefix)


def reset(executor) -> None:
    executor.__dict__.pop("smesh_state", None)
