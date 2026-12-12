# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from types import SimpleNamespace

import pytest

from agent_server.backend import HeadlessBackend
from executor.smesh import call_tool
from executor.smesh.state import SmeshState, group_ref, mesh_of, shape_ref


class _FakeGeomObj:
    def GetShapeType(self):
        return "SOLID"


class _objref_SHAPER_Object:
    def GetShapeStream(self):
        return b"stream"


class _objref_SHAPER_Group:
    pass


class _FakeMeshGroup:
    def __init__(self, name, size, gtype="FACE"):
        self._name, self._size, self._type = name, size, gtype

    def GetName(self):
        return self._name

    def GetType(self):
        return self._type

    def Size(self):
        return self._size


class _FakeNetgenParams:
    def __init__(self, max_size=8.0, min_size=2.0):
        self.max_size, self.min_size = max_size, min_size
        self.fineness, self.growth_rate = 2, 0.3
        self.local_sizes = []

    def GetName(self):
        return "NETGEN_Parameters"

    def GetMaxSize(self):
        return self.max_size

    def GetMinSize(self):
        return self.min_size

    def GetFineness(self):
        return self.fineness

    def GetGrowthRate(self):
        return self.growth_rate

    def SetMaxSize(self, v):
        self.max_size = v

    def SetMinSize(self, v):
        self.min_size = v

    def SetFineness(self, v):
        self.fineness = v

    def SetGrowthRate(self, v):
        self.growth_rate = v

    def SetSecondOrder(self, v):
        pass

    def SetLocalSizeOnShape(self, shape, size):
        self.local_sizes.append((shape, size))


class _FakeAlgo:
    def __init__(self, name, params=None):
        self._name = name
        self._params = params or _FakeNetgenParams()

    def GetName(self):
        return self._name

    def Parameters(self):
        return self._params

    def NumberOfSegments(self, n):
        return self

    def LocalLength(self, v):
        return self


class _FakeMesh:
    def __init__(self, *, shape=None, has_shape=True, hyps=None):
        self.exported = []
        self.cleared = False
        self.quadratic = False
        self.computed = 0
        self.removed_hyps = []
        self.removed_groups = []
        self._shape = shape if has_shape else None
        self._has_shape = has_shape
        self._hyps = list(hyps or ())
        self._groups = [_FakeMeshGroup("inlet", 12)]

    def HasShapeToMesh(self):
        return self._has_shape

    def GetShape(self):
        return self._shape

    def GetMesh(self):
        return self

    def GetSubMeshes(self):
        return list(getattr(self, "_submeshes", ()))

    def GetHypothesisList(self, shape=None):
        return list(self._hyps)

    def RemoveHypothesis(self, h, shape=None):
        self.removed_hyps.append(h)
        if h in self._hyps:
            self._hyps.remove(h)

    def Tetrahedron(self, algo=None, geom=None):
        a = _FakeAlgo("NETGEN_2D3D")
        self._hyps.extend([a, a.Parameters()])
        return a

    def Segment(self, algo=None, geom=None):
        a = _FakeAlgo("Regular_1D")
        self._hyps.append(a)
        return a

    def Quadrangle(self, algo=None, geom=None):
        a = _FakeAlgo("Quadrangle_2D")
        self._hyps.append(a)
        return a

    def Hexahedron(self, algo=None, geom=None):
        a = _FakeAlgo("Hexa_3D")
        self._hyps.append(a)
        return a

    def GroupOnGeom(self, geom, name, etype):
        g = _FakeMeshGroup(name, 20, str(etype))
        self._groups.append(g)
        return g

    def RemoveGroup(self, g):
        self.removed_groups.append(g)
        if g in self._groups:
            self._groups.remove(g)

    def Clear(self):
        self.cleared = True

    def ConvertToQuadratic(self, force):
        self.quadratic = True

    def Evaluate(self):
        return [100, 0, 0, 80]

    def Compute(self):
        self.computed += 1
        return True

    def NbNodes(self):
        return 42

    def NbEdges(self):
        return 10

    def NbFaces(self):
        return 24

    def NbVolumes(self):
        return 80

    def NbTriangles(self):
        return 24

    def NbQuadrangles(self):
        return 0

    def NbTetras(self):
        return 80

    def NbHexas(self):
        return 0

    def NbPrisms(self):
        return 0

    def NbPyramids(self):
        return 0

    def NbPolyhedrons(self):
        return 0

    def GetGroups(self):
        return list(self._groups)

    def GetComputeErrors(self):
        return []

    def GetMinMax(self, functor):
        return (1.0, 2.5)

    def ExportMED(self, path):
        self.exported.append(("med", path))


class _FakeStudy:
    def __init__(self, objects):
        # objects: list of (name, comp, entry, obj)
        self._objs = objects

    def FindObjectByName(self, name, comp):
        out = []
        for n, c, entry, obj in self._objs:
            if n == name and c == comp:
                so = SimpleNamespace(
                    GetName=lambda n=n: n,
                    GetID=lambda e=entry: e,
                    GetObject=lambda o=obj: o,
                    GetAllAttributes=lambda: ["AttributeName"],
                    GetFatherComponent=lambda c=c: SimpleNamespace(
                        GetObject=lambda c=c: SimpleNamespace(ComponentDataType=lambda c=c: c)
                    ),
                )
                out.append(so)
        return out

    def FindObjectIOR(self, ior):
        for n, c, entry, obj in self._objs:
            if str(id(obj)) == ior:
                return SimpleNamespace(
                    GetName=lambda n=n: n,
                    GetID=lambda e=entry: e,
                    GetObject=lambda o=obj: o,
                    GetFatherComponent=lambda c=c: SimpleNamespace(
                        GetObject=lambda c=c: SimpleNamespace(ComponentDataType=lambda c=c: c)
                    ),
                )
        return None


def _backend(study_objs, tmp_path=None, *, mesh_wrapper=None):
    study = _FakeStudy(study_objs)
    orb = SimpleNamespace(object_to_string=lambda o: str(id(o)))
    salome = SimpleNamespace(myStudy=study, orb=orb)

    def find_object(name, component=None):
        for n, c, _, obj in study_objs:
            if n == name and (component is None or c == component):
                return obj
        raise LookupError(name)

    mesh_wrapper = mesh_wrapper or _FakeMesh(shape=_FakeGeomObj())
    removed_meshes = []
    smesh = SimpleNamespace(
        Mesh=lambda obj, *a, **k: mesh_wrapper,
        RemoveMesh=lambda m: removed_meshes.append(m),
        GetVolume=lambda m: 1000.0,
        GetArea=lambda m: 600.0,
        GetFunctor=lambda *a: None,
        GetFilter=lambda *a: None,
    )
    geompy = SimpleNamespace(
        BasicProperties=lambda o: (0.0, 600.0, 1000.0),
        NumberOfFaces=lambda o: 6,
        RestoreShape=lambda s: _FakeGeomObj(),
    )
    smesh_mod = SimpleNamespace(
        FT_AspectRatio3D="AR3D", FT_MinimumAngle="MA", FT_ScaledJacobian="SJ",
        FACE="FACE", EDGE="EDGE", NODE="NODE", VOLUME="VOLUME",
        EntityType=SimpleNamespace(_items=["Entity_Node", "Entity_Edge", "Entity_Face", "Entity_Tetra"]),
    )
    smesh_builder = SimpleNamespace(
        NETGEN_1D2D3D="NETGEN_1D2D3D", NETGEN_1D2D="NETGEN_1D2D", NETGEN_2D="NETGEN_2D",
        NETGEN_3D="NETGEN_3D", Moderate="Moderate", Fine="Fine",
    )
    ns = {"salome": salome, "geompy": geompy, "smesh": smesh, "SMESH": smesh_mod,
          "smeshBuilder": smesh_builder, "find_object": find_object}
    b = HeadlessBackend(build_namespace=lambda live: ns)
    b.begin_session("r1")
    b.__dict__["smesh_state"] = SmeshState(dict(ns))
    b._removed_meshes = removed_meshes
    if tmp_path is not None:
        b.run_dir = str(tmp_path)
    return b, mesh_wrapper


def test_shape_ref_falls_back_to_geom_and_shaperstudy():
    b, _ = _backend([
        ("Box_1", "GEOM", "0:1:1:1", _FakeGeomObj()),
        ("Part_1", "SHAPERSTUDY", "0:1:2:1", _objref_SHAPER_Object()),
    ])
    assert shape_ref(b, "Box_1") == ('find_object("Box_1", "GEOM")', "geom_study")
    assert shape_ref(b, "Part_1") == ('_shaper_shape("Part_1")', "shaper_study")


def test_group_ref_falls_back_to_study_groups():
    b, _ = _backend([
        ("inlet", "SHAPERSTUDY", "0:1:2:1:1", _objref_SHAPER_Group()),
        ("wall", "GEOM", "0:1:1:1:1", _FakeGeomObj()),
    ])
    expr1, g1 = group_ref(b, "inlet")
    assert expr1 == '_shaper_shape("inlet")' and g1.owner == "shaper_study"
    expr2, g2 = group_ref(b, "wall")
    assert expr2 == 'find_object("wall", "GEOM")' and g2.owner == "geom_study"


def test_mesh_of_attaches_foreign_and_respects_allow_foreign():
    box = _FakeGeomObj()
    ng = _FakeNetgenParams(8.0, 2.0)
    wrapper = _FakeMesh(shape=box, hyps=[_FakeAlgo("NETGEN_2D3D", ng), ng])
    b, _ = _backend([
        ("UserBox", "GEOM", "0:1:1:1", box),
        ("Mesh_1", "SMESH", "0:1:3:1", object()),
    ], mesh_wrapper=wrapper)

    info = mesh_of(b, "Mesh_1")
    assert info.foreign is True
    assert info.shape == "UserBox"
    assert info.owner == "geom_study"
    assert info.dim == 3
    assert info.setup == "mesh_tetra"
    assert info.netgen == "Mesh_1_netgen"
    assert "inlet" in info.groups

    with pytest.raises(ValueError, match="existing mesh not built in this session"):
        mesh_of(b, "Mesh_1", allow_foreign=False)


def test_mesh_info_and_export_work_on_foreign_mesh(tmp_path):
    box = _FakeGeomObj()
    ng = _FakeNetgenParams(8.0, 2.0)
    wrapper = _FakeMesh(shape=box, hyps=[_FakeAlgo("NETGEN_2D3D", ng), ng])
    b, _ = _backend([
        ("UserBox", "GEOM", "0:1:1:1", box),
        ("Mesh_1", "SMESH", "0:1:3:1", object()),
    ], tmp_path=tmp_path, mesh_wrapper=wrapper)

    r_info = call_tool(b, "mesh_info", {"mesh": "Mesh_1"})
    assert r_info["ok"] is True
    assert r_info["nodes"] == 42
    assert r_info["volumes"] == 80
    assert r_info["shape"] == "UserBox"
    assert r_info["groups"] == {"inlet": 12}
    assert any("NETGEN_Parameters(max_size=8.0, min_size=2.0)" in h for h in r_info["hypotheses"])

    r_exp = call_tool(b, "export_mesh", {"mesh": "Mesh_1", "format": "med"})
    assert r_exp["ok"] is True
    assert wrapper.exported and wrapper.exported[0][0] == "med"
    assert len(r_exp["records"]) == 2
    assert r_exp["records"][0]["fn"] == "AttachMesh"
    assert 'find_object("Mesh_1", "SMESH")' in r_exp["records"][0]["code"]
    assert r_exp["records"][1]["fn"] == "Export"
    assert r_exp["records"][1].get("keep") is True


def test_foreign_mesh_in_place_local_size_and_compute_emits_binding_once():
    from salome_agent.build_graph import BuildGraph
    from salome_agent.nodes.assembler import render_script

    box = _FakeGeomObj()
    top = SimpleNamespace(GetMinShapeType=lambda: "FACE")
    ng = _FakeNetgenParams(8.0, 2.0)
    wrapper = _FakeMesh(shape=box, hyps=[_FakeAlgo("NETGEN_2D3D", ng), ng])
    b, _ = _backend([
        ("UserBox", "GEOM", "0:1:1:1", box),
        ("top", "GEOM", "0:1:1:2", top),
        ("Mesh_1", "SMESH", "0:1:3:1", object()),
    ], mesh_wrapper=wrapper)

    r_loc = call_tool(b, "local_size", {"mesh": "Mesh_1", "on": ["top"], "size": 1.5})
    assert r_loc["ok"] is True, r_loc
    assert ng.local_sizes == [(top, 1.5)]
    fns = [r["fn"] for r in r_loc["records"]]
    assert fns == ["AttachMesh", "AttachNetgen", "local_size"]

    r_cmp = call_tool(b, "compute", {"mesh": "Mesh_1"})
    assert r_cmp["ok"] is True and r_cmp["computed"] is True
    assert [r["fn"] for r in r_cmp["records"]] == ["AttachMesh", "Compute"]

    g = BuildGraph()
    g.requests.append("refine Mesh_1 on top")
    bid = g.add_block(0, "stage 1/1: smesh", "smesh", ["Mesh_1"])
    n_loc = g.append(bid, "local_size", {"mesh": "Mesh_1", "on": ["top"], "size": 1.5}, r_loc["records"], 0, module="smesh")
    n_cmp = g.append(bid, "compute", {"mesh": "Mesh_1"}, r_cmp["records"], 0, module="smesh")
    script = render_script(g, "r1")
    assert script.count('find_object("Mesh_1", "SMESH")') == 1
    assert "Mesh_1_netgen = next(h for h in Mesh_1.GetHypothesisList(Mesh_1.GetShape())" in script
    assert 'Mesh_1_netgen.SetLocalSizeOnShape(find_object("top", "GEOM"), 1.5)' in script
    assert "Mesh_1.Compute()" in script

    # Editing local_size rebuilds the later compute on the same foreign mesh.
    assert g.rebuilt_by(n_loc) == [n_loc, n_cmp]

    # Deleting local_size keeps compute, Mesh_1 in result_names, and AttachMesh in result.py.
    g.delete(n_loc)
    assert n_cmp in g.nodes
    assert g.blocks[0].result_names == ["Mesh_1"]
    b2 = g.add_block(1, "turn 2: amend (SMESH)", "smesh", [])
    g.append(b2, "compute", {"mesh": "Mesh_1"}, r_cmp["records"], 1, module="smesh")
    script_after = render_script(g, "r1")
    assert script_after.count('find_object("Mesh_1", "SMESH")') == 1
    assert "Mesh_1.Compute()" in script_after


def test_foreign_mesh_preset_replacement_and_group_replace():
    box = _FakeGeomObj()
    inlet = SimpleNamespace(GetMinShapeType=lambda: "FACE")
    ng = _FakeNetgenParams(8.0, 2.0)
    wrapper = _FakeMesh(shape=box, hyps=[_FakeAlgo("NETGEN_2D3D", ng), ng])
    b, _ = _backend([
        ("UserBox", "GEOM", "0:1:1:1", box),
        ("inlet", "GEOM", "0:1:1:2", inlet),
        ("Mesh_1", "SMESH", "0:1:3:1", object()),
    ], mesh_wrapper=wrapper)

    r_hex = call_tool(b, "mesh_hexa", {"mesh": "Mesh_1", "segments": 5})
    assert r_hex["ok"] is True, r_hex
    assert len(wrapper.removed_hyps) == 2
    assert r_hex["records"][0]["fn"] == "AttachMesh"
    assert "RemoveHypothesis" in r_hex["records"][1]["code"]

    r_grp = call_tool(b, "group_on_geometry", {"mesh": "Mesh_1", "group": "inlet", "element_type": "node"})
    assert r_grp["ok"] is True, r_grp
    assert "replaced" in r_grp.get("note", "")
    assert len(wrapper.removed_groups) == 1

    r_quad = call_tool(b, "convert_to_quadratic", {"mesh": "Mesh_1"})
    assert r_quad["ok"] is True and wrapper.quadratic is True

    r_clr = call_tool(b, "clear_mesh", {"mesh": "Mesh_1"})
    assert r_clr["ok"] is True and wrapper.cleared is True


def test_foreign_mesh_stale_corba_handle_evicts_and_reattaches():
    box = _FakeGeomObj()
    old_wrapper = _FakeMesh(shape=box, has_shape=True)
    old_wrapper.NbVolumes = lambda: 50
    new_wrapper = _FakeMesh(shape=None, has_shape=False)
    new_wrapper.NbVolumes = lambda: 12
    b, _ = _backend([
        ("Mesh_1", "SMESH", "0:1:3:1", object()),
    ], mesh_wrapper=old_wrapper)

    r1 = call_tool(b, "mesh_info", {"mesh": "Mesh_1"})
    assert r1["ok"] is True and r1["volumes"] == 50

    # Simulate File -> New study: old CORBA handle becomes non-existent, study now holds new_wrapper.
    old_wrapper._non_existent = lambda: True
    b.namespace["smesh"].Mesh = lambda obj: new_wrapper

    r2 = call_tool(b, "mesh_info", {"mesh": "Mesh_1"})
    assert r2["ok"] is True and r2["volumes"] == 12
    assert b.smesh_state.meshes["Mesh_1"].has_shape is False


def test_foreign_mesh_without_geometry_allows_non_geom_tools_only(tmp_path):
    wrapper = _FakeMesh(shape=None, has_shape=False)
    b, _ = _backend([("ImportedMesh", "SMESH", "0:1:3:1", object())], tmp_path=tmp_path, mesh_wrapper=wrapper)

    assert call_tool(b, "mesh_info", {"mesh": "ImportedMesh"})["ok"] is True
    assert call_tool(b, "convert_to_quadratic", {"mesh": "ImportedMesh"})["ok"] is True
    assert call_tool(b, "clear_mesh", {"mesh": "ImportedMesh"})["ok"] is True
    assert call_tool(b, "export_mesh", {"mesh": "ImportedMesh", "format": "med"})["ok"] is True

    for tool_name, args in [
        ("mesh_tetra", {"mesh": "ImportedMesh", "max_size": 5.0}),
        ("compute", {"mesh": "ImportedMesh"}),
        ("local_size", {"mesh": "ImportedMesh", "on": ["top"], "size": 1.0}),
    ]:
        r = call_tool(b, tool_name, args)
        assert r["ok"] is False
        assert "no underlying geometry" in r["error"]


def test_foreign_mesh_non_identifier_name_sanitised():
    from salome_agent.build_graph import BuildGraph
    from salome_agent.nodes.assembler import render_script

    box = _FakeGeomObj()
    wrapper = _FakeMesh(shape=box)
    b, _ = _backend([
        ("UserBox", "GEOM", "0:1:1:1", box),
        ("My Mesh-1", "SMESH", "0:1:3:1", object()),
    ], mesh_wrapper=wrapper)

    r_tet = call_tool(b, "mesh_tetra", {"mesh": "My Mesh-1", "max_size": 5.0})
    assert r_tet["ok"] is True, r_tet
    r_cmp = call_tool(b, "compute", {"mesh": "My Mesh-1"})
    assert r_cmp["ok"] is True, r_cmp

    g = BuildGraph()
    g.requests.append("remesh My Mesh-1")
    bid = g.add_block(0, "stage 1/1: smesh", "smesh", ["My Mesh-1"])
    g.append(bid, "mesh_tetra", {"mesh": "My Mesh-1", "max_size": 5.0}, r_tet["records"], 0, module="smesh")
    g.append(bid, "compute", {"mesh": "My Mesh-1"}, r_cmp["records"], 0, module="smesh")
    script = render_script(g, "r1")
    assert '_mesh_My_Mesh_1 = smesh.Mesh(find_object("My Mesh-1", "SMESH"))' in script
    assert "_mesh_My_Mesh_1.Compute()" in script


def test_foreign_non_netgen_local_size_replaces_previous_hypothesis():
    box = _FakeGeomObj()
    top = SimpleNamespace(GetMinShapeType=lambda: "FACE")
    simple_hyp = SimpleNamespace(GetName=lambda: "NETGEN_SimpleParameters_3D")
    prev_ll = SimpleNamespace(GetName=lambda: "LocalLength")
    wrapper = _FakeMesh(shape=box, hyps=[_FakeAlgo("NETGEN_2D3D"), simple_hyp, prev_ll])
    b, _ = _backend([
        ("UserBox", "GEOM", "0:1:1:1", box),
        ("top", "GEOM", "0:1:1:2", top),
        ("Mesh_1", "SMESH", "0:1:3:1", object()),
    ], mesh_wrapper=wrapper)

    r = call_tool(b, "local_size", {"mesh": "Mesh_1", "on": ["top"], "size": 5.0})
    assert r["ok"] is True, r
    assert prev_ll in wrapper.removed_hyps
    assert "RemoveHypothesis" in r["records"][-1]["code"]


def test_preset_reset_clears_submesh_hypotheses_and_forget_cleans_group_submesh():
    from executor.smesh.editing import forget
    from executor.smesh.state import GeoGroup

    box = _FakeGeomObj()
    top = SimpleNamespace(GetMinShapeType=lambda: "FACE")
    sub_hyp = SimpleNamespace(GetName=lambda: "NETGEN_2D_ONLY")
    wrapper = _FakeMesh(shape=box, hyps=[_FakeAlgo("NETGEN_2D3D"), sub_hyp])
    wrapper._submeshes = [SimpleNamespace(GetSubShape=lambda: top)]
    b, _ = _backend([
        ("UserBox", "GEOM", "0:1:1:1", box),
        ("top", "GEOM", "0:1:1:2", top),
        ("Mesh_1", "SMESH", "0:1:3:1", object()),
    ], mesh_wrapper=wrapper)

    # Preset switch clears sub-mesh hypotheses too
    r_hex = call_tool(b, "mesh_hexa", {"mesh": "Mesh_1", "segments": 5})
    assert r_hex["ok"] is True, r_hex
    assert sub_hyp in wrapper.removed_hyps
    assert "GetSubMeshes()" in r_hex["records"][-1]["code"]

    # Forgetting a geo_group removes its sub-mesh hypotheses on attached meshes
    st = b.__dict__["smesh_state"]
    ll = SimpleNamespace(GetName=lambda: "LocalLength")
    wrapper._hyps.append(ll)
    st.geo_groups["top"] = GeoGroup("UserBox", "geom", "face")
    st.ns["top"] = top
    st.meshes["Mesh_1"].submeshes["top"] = "Mesh_1_a1_top"
    assert forget(b, ["top"]) == ["top"]
    assert ll in wrapper.removed_hyps
    assert "top" not in st.meshes["Mesh_1"].submeshes


def test_forget_and_clear_never_remove_foreign_mesh():
    from executor.smesh.editing import clear, forget

    box = _FakeGeomObj()
    wrapper = _FakeMesh(shape=box)
    b, _ = _backend([
        ("UserBox", "GEOM", "0:1:1:1", box),
        ("Mesh_1", "SMESH", "0:1:3:1", object()),
    ], mesh_wrapper=wrapper)

    call_tool(b, "mesh_info", {"mesh": "Mesh_1"})
    assert forget(b, ["Mesh_1"]) == []
    assert b._removed_meshes == []
    clear(b)
    assert b._removed_meshes == []


def test_name_subshapes_refuses_foreign_shaperstudy_shape():
    b, _ = _backend([("Part_1", "SHAPERSTUDY", "0:1:2:1", _objref_SHAPER_Object())])
    r = call_tool(b, "name_subshapes", {"shape": "Part_1", "ids": [1], "name": "top"})
    assert r["ok"] is False
    assert "SHAPERSTUDY" in r["error"]
