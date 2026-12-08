# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from types import SimpleNamespace

import pytest

from agent_server.backend import HeadlessBackend
from executor.geom import call_tool
from executor.geom.helpers import get_shape
from salome_agent.build_graph import BuildGraph
from salome_agent.codegen import generate
from salome_agent.nodes.assembler import render_script


class _FakeShape:
    def __init__(self, tag="solid"):
        self.tag = tag

    def GetShapeType(self):
        return "SOLID"

    def GetColor(self):
        return SimpleNamespace(R=-1, G=-1, B=-1)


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

    def FindComponent(self, comp):
        children = [
            SimpleNamespace(
                GetName=lambda n=n: n,
                GetID=lambda e=entry: e,
                GetObject=lambda o=obj: o,
                GetAllAttributes=lambda: ["AttributeName"],
                children=[],
            )
            for n, c, entry, obj in self._objs if c == comp
        ]
        if not children:
            return None
        return SimpleNamespace(children=children)

    def NewChildIterator(self, sobj):
        items = list(getattr(sobj, "children", []))
        idx = [0]

        class _It:
            def More(self):
                return idx[0] < len(items)

            def Value(self):
                return items[idx[0]]

            def Next(self):
                idx[0] += 1

        return _It()


def _backend(study_objs):
    study = _FakeStudy(study_objs)
    salome = SimpleNamespace(myStudy=study)

    def find_object(name, component=None):
        for n, c, _, obj in study_objs:
            if n == name and (component is None or c == component):
                return obj
        raise LookupError(name)

    geompy = SimpleNamespace(
        ShapeType={"GROUP": 37, "EDGE": 6, "FACE": 4, "SOLID": 2},
        CheckShape=lambda s, *a: (True, "valid"),
        BoundingBox=lambda s, *a: (0.0, 10.0, 0.0, 20.0, 0.0, 30.0),
        BasicProperties=lambda s: (0.0, 600.0, 1000.0),
        NumberOfFaces=lambda s: 6,
        SubShapeAllIDs=lambda s, t: [1, 2, 3, 4],
        MakeCut=lambda a, b: _FakeShape("cut"),
        MakeTranslation=lambda s, dx, dy, dz: _FakeShape("tr"),
        MakeFillet=lambda s, r, st, ids: _FakeShape("fillet"),
        addToStudy=lambda s, n: None,
    )
    b = HeadlessBackend(build_namespace=lambda live: {
        "salome": salome, "geompy": geompy, "smesh": object(), "find_object": find_object,
    })
    b.begin_session("r1")
    return b


def test_get_shape_resolves_owned_foreign_geom_and_refuses_shaperstudy():
    box = _FakeShape("box")
    sh = _FakeShape("sh")
    b = _backend([("Box_1", "GEOM", "0:1:1:1", box), ("Part_1", "SHAPERSTUDY", "0:1:2:1", sh)])
    owned = _FakeShape("owned")
    b.geom_bindings["sa_r1_box_1"] = owned

    obj, ref = get_shape(b, "sa_r1_box_1")
    assert obj is owned and ref == {"kind": "ref", "value": "sa_r1_box_1"}

    obj2, ref2 = get_shape(b, "Box_1")
    assert obj2 is box and ref2 == {"kind": "study", "value": "Box_1", "component": "GEOM"}
    assert "Box_1" not in b.geom_bindings

    with pytest.raises(ValueError, match="SHAPERSTUDY"):
        get_shape(b, "Part_1")

    with pytest.raises(KeyError):
        get_shape(b, "Missing")


def test_geom_queries_and_ops_work_on_foreign_geom_shape():
    box = _FakeShape("box")
    b = _backend([("Box_1", "GEOM", "0:1:1:1", box)])
    b.geom_bindings["sa_r1_cyl_1"] = _FakeShape("cyl")

    r_chk = call_tool(b, "check_shape", {"shape": "Box_1"})
    assert r_chk["ok"] is True

    r_meas = call_tool(b, "measure", {"names": ["Box_1"]})
    assert r_meas["ok"] is True and r_meas["measurements"]["Box_1"] is not None

    r_list = call_tool(b, "list_study_objects", {})
    assert "Box_1" in r_list["names"] and "sa_r1_cyl_1" in r_list["names"]

    r_cut = call_tool(b, "cut", {"main": "Box_1", "tools": ["sa_r1_cyl_1"]})
    assert r_cut["ok"] is True
    assert r_cut["records"][0]["args"][0] == {"kind": "study", "value": "Box_1", "component": "GEOM"}
    assert "Box_1" not in b.geom_bindings

    r_tr = call_tool(b, "translate", {"shape": "Box_1", "dx": 5, "dy": 0, "dz": 0})
    assert r_tr["ok"] is True
    assert r_tr["records"][0]["args"][0] == {"kind": "study", "value": "Box_1", "component": "GEOM"}

    r_fil = call_tool(b, "fillet_edges", {"shape": "Box_1", "edges": [1], "radius": 1.0})
    assert r_fil["ok"] is True
    assert r_fil["records"][0]["args"][0] == {"kind": "study", "value": "Box_1", "component": "GEOM"}

    r_col = call_tool(b, "set_color", {"shape": "Box_1", "red": 255, "green": 0, "blue": 0})
    assert r_col["ok"] is False and "not built in this session" in r_col["error"]


def test_codegen_study_component_and_keep_flag():
    rec = {
        "fn": "MakeTranslation",
        "args": [
            {"kind": "study", "value": "Box_1", "component": "GEOM"},
            {"kind": "literal", "value": 5.0},
            {"kind": "literal", "value": 0.0},
            {"kind": "literal", "value": 0.0},
        ],
        "out_vars": ["tr_1"],
        "publish": ["tr_1"],
    }
    code = generate([rec], ["tr_1"])
    assert 'find_object("Box_1", "GEOM")' in code

    exp_rec = {
        "fn": "Export",
        "emit": "stmt",
        "code": 'smesh.Mesh(find_object("Mesh_1", "SMESH")).ExportMED("Mesh_1.med")',
        "args": [],
        "out_vars": [],
        "publish": None,
        "keep": True,
    }
    exp_code = generate([exp_rec], [])
    assert 'find_object("Mesh_1", "SMESH")' in exp_code


def test_assembler_emits_component_find_object_and_note():
    g = BuildGraph()
    g.requests.append("translate Box_1")
    bid = g.add_block(0, "stage 1/1: geom", "geom", ["tr_1"])
    g.append(bid, "translate", {"shape": "Box_1", "dx": 5}, [{
        "fn": "MakeTranslation",
        "args": [
            {"kind": "study", "value": "Box_1", "component": "GEOM"},
            {"kind": "literal", "value": 5.0},
            {"kind": "literal", "value": 0.0},
            {"kind": "literal", "value": 0.0},
        ],
        "out_vars": ["tr_1"],
        "publish": ["tr_1"],
    }], 0, module="geom")
    script = render_script(g, "r1")
    assert "def find_object(name, component=None):" in script
    assert "pre-existing objects" in script
    assert script.index("def find_object") < script.index('find_object("Box_1", "GEOM")')
