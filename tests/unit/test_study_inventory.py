# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from types import SimpleNamespace

import pytest

from agent_server.backend import (
    HeadlessBackend, display_names, forget_names, hide_names,
    list_study_inventory, resolve_study_object,
)
from agent_server.core import Core
from agent_server.namespace import _find_object_factory


class _Iter:
    def __init__(self, items):
        self._items, self._i = list(items), 0

    def More(self):
        return self._i < len(self._items)

    def Value(self):
        return self._items[self._i]

    def Next(self):
        self._i += 1


class _FakeGeomObj:
    def __init__(self, shape_type="SOLID", is_group=False):
        self._st = shape_type
        self._is_group = is_group

    def GetShapeType(self):
        return self._st

    def GetType(self):
        return 37 if self._is_group else 1


class _objref_SHAPER_Object:
    pass


class _objref_SHAPER_Group:
    pass


class _FakeSmeshObj:
    def __init__(self, kind="mesh"):
        self._kind = kind


def _sobj(name, entry, obj=None, children=(), attrs=("AttributeName",)):
    so = SimpleNamespace(
        name=name,
        entry=entry,
        obj=obj,
        children=list(children),
        attrs=list(attrs),
    )
    so.GetName = lambda: so.name
    so.GetID = lambda: so.entry
    so.GetObject = lambda: so.obj
    so.GetAllAttributes = lambda: so.attrs
    return so


class FakeTreeStudy:
    def __init__(self, components: dict):
        # components: {"GEOM": [_sobj, ...], ...}
        self._comps = {
            c: _sobj(c, f"0:1:{i + 1}", children=objs)
            for i, (c, objs) in enumerate(components.items())
        }
        self._root = _sobj("root", "0:1", children=list(self._comps.values()))
        self.removed = []

    def FindObjectID(self, oid):
        if oid == "0:1":
            return self._root
        return None

    def FindComponent(self, comp):
        return self._comps.get(comp)

    def NewChildIterator(self, sobj):
        return _Iter(sobj.children)

    def FindObjectByName(self, name, comp):
        c = self._comps.get(comp)
        if c is None:
            return []
        found = []

        def walk(so):
            for ch in so.children:
                if ch.GetAllAttributes() and ch.GetName() == name:
                    found.append(ch)
                walk(ch)

        walk(c)
        return found

    def NewBuilder(self):
        study = self

        class B:
            def RemoveObjectWithChildren(self, so):
                study.removed.append(so.GetName())
                so.attrs = []

        return B()


def _ns(study):
    salome = SimpleNamespace(myStudy=study)
    geompy = SimpleNamespace(ShapeType={"GROUP": 37})
    return {
        "salome": salome,
        "geompy": geompy,
        "smesh": object(),
        "find_object": _find_object_factory(salome),
    }


def test_list_study_inventory_walks_components_and_children():
    g_grp = _sobj("top_face", "0:1:1:1:1", obj=_FakeGeomObj("FACE", is_group=True))
    g_box = _sobj("Box_1", "0:1:1:1", obj=_FakeGeomObj("SOLID"), children=[g_grp])
    g_deleted = _sobj("deleted", "0:1:1:2", obj=_FakeGeomObj("SOLID"), attrs=())
    sh_grp = _sobj("inlet", "0:1:2:1:1", obj=_objref_SHAPER_Group())
    sh_box = _sobj("Part_1", "0:1:2:1", obj=_objref_SHAPER_Object(), children=[sh_grp])
    m_grp = _sobj("wall_faces", "0:1:3:1:1", obj=_FakeSmeshObj("group"))
    m_1 = _sobj("Mesh_1", "0:1:3:1", obj=_FakeSmeshObj("mesh"), children=[m_grp])

    study = FakeTreeStudy({
        "GEOM": [g_box, g_deleted],
        "SHAPERSTUDY": [sh_box],
        "SMESH": [m_1],
        "OTHER": [_sobj("ignored", "0:1:4:1")],
    })
    b = HeadlessBackend(build_namespace=lambda live: _ns(study))
    b.begin_session("r1")
    b.geom_bindings["sa_r1_box_1"] = object()

    items = list_study_inventory(b, is_visible=lambda e: e in {"0:1:1:1", "0:1:3:1"})
    by_name = {x["name"]: x for x in items}
    assert set(by_name) == {"Box_1", "top_face", "Part_1", "inlet", "Mesh_1", "wall_faces"}
    assert by_name["Box_1"] == {
        "name": "Box_1", "component": "GEOM", "entry": "0:1:1:1",
        "kind": "solid", "parent": None, "visible": True, "owned": False,
    }
    assert by_name["top_face"]["kind"] == "group"
    assert by_name["top_face"]["parent"] == "Box_1"
    assert by_name["top_face"]["visible"] is False
    assert by_name["Part_1"]["component"] == "SHAPERSTUDY"
    assert by_name["Part_1"]["kind"] == "shape"
    assert by_name["inlet"]["kind"] == "group"
    assert by_name["inlet"]["parent"] == "Part_1"
    assert by_name["Mesh_1"]["kind"] == "mesh"
    assert by_name["Mesh_1"]["visible"] is True
    assert by_name["wall_faces"]["parent"] == "Mesh_1"
    assert by_name["wall_faces"]["kind"] == "mesh_group"


def test_list_study_inventory_headless_has_visible_none_and_marks_owned():
    g_foreign = _sobj("Box_1", "0:1:1:1", obj=_FakeGeomObj("SOLID"))
    g_owned = _sobj("sa_r1_box_1", "0:1:1:2", obj=_FakeGeomObj("SOLID"))
    study = FakeTreeStudy({"GEOM": [g_foreign, g_owned]})
    b = HeadlessBackend(build_namespace=lambda live: _ns(study))
    b.begin_session("r1")
    b.geom_bindings["sa_r1_box_1"] = g_owned.obj

    items = b.list_study()
    by_name = {x["name"]: x for x in items}
    assert by_name["Box_1"]["visible"] is None
    assert by_name["Box_1"]["owned"] is False
    assert by_name["sa_r1_box_1"]["owned"] is True


def test_core_list_study_delegates_to_backend():
    study = FakeTreeStudy({"GEOM": [_sobj("Box_1", "0:1:1:1", obj=_FakeGeomObj("SOLID"))]})
    b = HeadlessBackend(build_namespace=lambda live: _ns(study))
    resp = Core(b).handle({"id": 7, "cmd": "list_study"})
    assert resp["id"] == 7
    assert len(resp["objects"]) == 1
    assert resp["objects"][0]["name"] == "Box_1"


def test_resolve_study_object_unique_visible_and_ambiguous():
    b1 = _sobj("Box_1", "0:1:1:1", obj=_FakeGeomObj("SOLID"))
    b2 = _sobj("Box_1", "0:1:1:2", obj=_FakeGeomObj("SOLID"))
    study = FakeTreeStudy({"GEOM": [b1, b2]})
    b = HeadlessBackend(build_namespace=lambda live: _ns(study))

    # Ambiguous in headless (no visibility)
    with pytest.raises(ValueError, match="multiple.*Box_1"):
        resolve_study_object(b, "Box_1", ("GEOM",))

    # Disambiguated when exactly one is visible
    sobj, comp = resolve_study_object(b, "Box_1", ("GEOM",), is_visible=lambda e: e == "0:1:1:2")
    assert sobj is b2 and comp == "GEOM"

    # Missing raises LookupError
    with pytest.raises(LookupError, match="Nope"):
        resolve_study_object(b, "Nope", ("GEOM",))


def test_forget_ownership_guard_never_removes_foreign_objects():
    foreign = _sobj("Box_1", "0:1:1:1", obj=_FakeGeomObj("SOLID"))
    owned = _sobj("sa_r1_box_1", "0:1:1:2", obj=_FakeGeomObj("SOLID"))
    study = FakeTreeStudy({"GEOM": [foreign, owned]})
    b = HeadlessBackend(build_namespace=lambda live: _ns(study))
    b.begin_session("r1")
    b.geom_bindings["sa_r1_box_1"] = owned.obj

    r = b.forget(["Box_1", "sa_r1_box_1"])
    assert r["removed"] == ["sa_r1_box_1"]
    assert study.removed == ["sa_r1_box_1"]
    assert foreign.GetAllAttributes() != []


def test_display_and_hide_guard_skips_unowned_objects():
    foreign = _sobj("Box_1", "0:1:1:1", obj=_FakeGeomObj("SOLID"))
    owned = _sobj("sa_r1_box_1", "0:1:1:2", obj=_FakeGeomObj("SOLID"))
    study = FakeTreeStudy({"GEOM": [foreign, owned]})
    shown, hidden = [], []
    r1 = display_names(_ns(study), ["Box_1", "sa_r1_box_1"], shown.append,
                       owned={"sa_r1_box_1"}, name_prefix="sa_r1_")
    r2 = hide_names(_ns(study), ["Box_1", "sa_r1_box_1"], hidden.append,
                    owned={"sa_r1_box_1"}, name_prefix="sa_r1_")
    assert r1["shown"] == ["sa_r1_box_1"]
    assert r2["hidden"] == ["sa_r1_box_1"]
    assert shown == ["0:1:1:2"] and hidden == ["0:1:1:2"]


def test_find_object_component_filter():
    sh_obj = _objref_SHAPER_Object()
    g_obj = _FakeGeomObj("SOLID")
    study = FakeTreeStudy({
        "SHAPERSTUDY": [_sobj("Box_1", "0:1:2:1", obj=sh_obj)],
        "GEOM": [_sobj("Box_1", "0:1:1:1", obj=g_obj)],
    })
    find_object = _find_object_factory(SimpleNamespace(myStudy=study))
    assert find_object("Box_1", "GEOM") is g_obj
    assert find_object("Box_1", "SHAPERSTUDY") is sh_obj
    assert find_object("Box_1") is sh_obj  # backwards-compatible walk from 0:1
