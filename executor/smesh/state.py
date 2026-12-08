# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""The run's meshes, the named geometry groups they use, and what every SMESH
tool shares: resolving names, running SMESH code, recording it.

Every change is made by executing the same source line that goes into
result.py, so the live study and the generated script cannot drift."""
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
    def __init__(self, shape: str, owner: str, *, foreign: bool = False, mesh_obj=None):
        self.shape, self.owner = shape, owner
        self.foreign = foreign
        self.mesh_obj = mesh_obj
        self.dim: int | None = None
        self.setup: str | None = None
        # var of the NETGEN parameters when a NETGEN preset meshes it
        self.netgen: str | None = None
        # (dimension, group or None) -> algorithm var
        self.algos: dict = {}
        # group -> algorithm var of its local setup (sub-mesh)
        self.submeshes: dict = {}
        # mesh group name -> geometry group name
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


def shape_ref(executor, name) -> tuple:
    st = state(executor)
    if not isinstance(name, str):
        raise ValueError(f"shape must be one published name, got {name!r}")
    if name in st.geo_groups:
        return group_ref(executor, name)[0], st.geo_groups[name].owner
    sh = _shaper(executor)
    if sh is not None and name in sh.objects:
        return f'_shaper_shape("{name}")', "shaper"
    if name in executor.geom_bindings:
        st.ns[name] = executor.geom_bindings[name]
        return name, "geom"
    found = _study_lookup(executor, name, ("SHAPERSTUDY", "GEOM"))
    if found is not None:
        _, comp = found
        if comp == "SHAPERSTUDY":
            return f'_shaper_shape("{name}")', "shaper_study"
        if "find_object" not in st.ns and "find_object" in executor.namespace:
            st.ns["find_object"] = executor.namespace["find_object"]
        return f'find_object("{name}", "GEOM")', "geom_study"
    known = sorted([*((sh.objects if sh else {})), *executor.geom_bindings, *st.geo_groups])
    raise ValueError(f"no published shape or group named {name!r}; published: "
                     f"{', '.join(known) or 'none'}")


def group_ref(executor, name) -> tuple:
    st = state(executor)
    g = st.geo_groups.get(name)
    if g is None:
        sh = _shaper(executor)
        if sh is not None and name in getattr(sh, "groups", {}):
            g = st.geo_groups[name] = GeoGroup(sh.groups[name], "shaper", "")
        else:
            found = _study_lookup(executor, name, ("SHAPERSTUDY", "GEOM"))
            if found is not None:
                _, comp = found
                if comp == "SHAPERSTUDY":
                    return f'_shaper_shape("{name}")', GeoGroup("", "shaper_study", "")
                if "find_object" not in st.ns and "find_object" in executor.namespace:
                    st.ns["find_object"] = executor.namespace["find_object"]
                return f'find_object("{name}", "GEOM")', GeoGroup("", "geom_study", "")
            raise ValueError(f"no named group {name!r}; name faces or edges with "
                             "name_subshapes first")
    return (f'_shaper_shape("{name}")' if g.owner == "shaper" else name), g


def mesh_of(executor, name, *, allow_foreign: bool = False) -> MeshInfo:
    st = state(executor)
    m = st.meshes.get(name)
    if m is not None:
        return m
    if isinstance(name, str):
        found = _study_lookup(executor, name, ("SMESH",))
        if found is not None:
            if not allow_foreign:
                raise ValueError(
                    f"{name} is an existing mesh not built in this session; "
                    "in-place mesh editing is not supported yet — create a new "
                    "mesh on its geometry instead")
            sobj, _ = found
            return MeshInfo("", "smesh_study", foreign=True,
                            mesh_obj=st.ns["smesh"].Mesh(sobj.GetObject()))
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
