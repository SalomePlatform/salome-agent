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
    def __init__(self, name, size):
        self._name, self._size = name, size

    def GetName(self):
        return self._name

    def Size(self):
        return self._size


class _FakeMesh:
    def __init__(self):
        self.exported = []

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
        return [_FakeMeshGroup("inlet", 12)]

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
                )
                out.append(so)
        return out


def _backend(study_objs, tmp_path=None):
    study = _FakeStudy(study_objs)
    salome = SimpleNamespace(myStudy=study)

    def find_object(name, component=None):
        for n, c, _, obj in study_objs:
            if n == name and (component is None or c == component):
                return obj
        raise LookupError(name)

    mesh_wrapper = _FakeMesh()
    smesh = SimpleNamespace(
        Mesh=lambda obj, *a, **k: mesh_wrapper,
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
    )
    ns = {"salome": salome, "geompy": geompy, "smesh": smesh, "SMESH": smesh_mod,
          "find_object": find_object}
    b = HeadlessBackend(build_namespace=lambda live: ns)
    b.begin_session("r1")
    b.__dict__["smesh_state"] = SmeshState(dict(ns))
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


def test_mesh_of_allows_foreign_read_only_and_refuses_mutating():
    b, wrapper = _backend([("Mesh_1", "SMESH", "0:1:3:1", object())])
    info = mesh_of(b, "Mesh_1", allow_foreign=True)
    assert info.foreign is True
    assert info.mesh_obj is wrapper

    with pytest.raises(ValueError, match="existing mesh not built in this session"):
        mesh_of(b, "Mesh_1", allow_foreign=False)


def test_mesh_info_and_export_work_on_foreign_mesh(tmp_path):
    b, wrapper = _backend([("Mesh_1", "SMESH", "0:1:3:1", object())], tmp_path=tmp_path)
    r_info = call_tool(b, "mesh_info", {"mesh": "Mesh_1"})
    assert r_info["ok"] is True
    assert r_info["nodes"] == 42
    assert r_info["volumes"] == 80
    assert r_info["groups"] == {"inlet": 12}

    r_exp = call_tool(b, "export_mesh", {"mesh": "Mesh_1", "format": "med"})
    assert r_exp["ok"] is True
    assert wrapper.exported and wrapper.exported[0][0] == "med"
    rec = r_exp["records"][0]
    assert 'find_object("Mesh_1", "SMESH")' in rec["code"]
    assert rec.get("keep") is True


def test_name_subshapes_refuses_foreign_shaperstudy_shape():
    b, _ = _backend([("Part_1", "SHAPERSTUDY", "0:1:2:1", _objref_SHAPER_Object())])
    r = call_tool(b, "name_subshapes", {"shape": "Part_1", "ids": [1], "name": "top"})
    assert r["ok"] is False
    assert "SHAPERSTUDY" in r["error"]
