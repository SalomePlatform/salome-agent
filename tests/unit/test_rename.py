# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""Unit tests for object renaming across GEOM, SHAPER, SMESH, agent_server,
replay, amend, and tool_specialist on feat/362 (session-built + pre-existing)."""
from types import SimpleNamespace

import pytest

from agent_server.backend import (
    HeadlessBackend,
    _owned_names,
    display_names,
    evict_stale_geom,
    forget_names,
    hide_names,
    list_study_inventory,
    rename_in_study,
)
from agent_server.core import Core
from executor.geom import call_tool as geom_call, check_results as geom_check
from executor.geom.helpers import get_shape
from executor.shaper import state as sh_state
from executor.shaper.queries import tool_rename_object as shaper_rename
from executor.smesh import call_tool as smesh_call, check_results as smesh_check
from executor.smesh.editing import forget as smesh_forget
from executor.smesh.state import GeoGroup, MeshInfo, SmeshState, shape_ref
from executor.study_naming import validate_study_name
from salome_agent.build_graph import BuildGraph
from salome_agent.nodes.assembler import render_script
from salome_agent.replay import ReplayFailed, _swap, apply_delete, apply_edit, rebuild_all, sync
from salome_agent.study_context import rename_call
from salome_agent.specialists.amend import AmendSession, _snapshot, display_names_of


# ---------------------------------------------------------------------------
# Helpers & fakes
# ---------------------------------------------------------------------------
class _FakeData:
    def __init__(self, name: str, valid: bool = True):
        self._name = name
        self._valid = valid

    def name(self):
        return self._name

    def setName(self, n: str):
        self._name = n

    def isValid(self):
        return self._valid


class _FakeShaperResult:
    def __init__(self, name: str, kind: str = "SOLID"):
        self._data = _FakeData(name)
        self._kind = kind
        self.displayed = True

    def data(self):
        return self._data

    def shape(self):
        return SimpleNamespace(shapeTypeStr=lambda: self._kind)

    def isConcealed(self):
        return False

    def setDisplayed(self, v: bool):
        self.displayed = v


class _FakeShaperFeat:
    def __init__(self, kind: str, name: str, results: list[_FakeShaperResult]):
        self._kind = kind
        self._data = _FakeData(name)
        self._results = list(results)

    def getKind(self):
        return self._kind

    def data(self):
        return self._data

    def results(self):
        return list(self._results)

    def firstResult(self):
        return self._results[0] if self._results else None

    def error(self):
        return ""


class _FakeSObj:
    def __init__(self, name: str, comp: str, entry: str, obj=None, children=None):
        self._name = name
        self._comp = comp
        self._entry = entry
        self._obj = obj
        self.children = list(children or [])

    def GetName(self):
        return self._name

    def GetID(self):
        return self._entry

    def GetObject(self):
        return self._obj

    def GetAllAttributes(self):
        return ["AttributeName"]


class _FakeBuilder:
    def __init__(self, study):
        self._study = study

    def SetName(self, sobj, new_name: str):
        sobj._name = new_name

    def RemoveObjectWithChildren(self, sobj):
        self._study._remove(sobj)


class _FakeStudy:
    def __init__(self):
        self.components: dict[str, _FakeSObj] = {}
        self.by_id: dict[str, _FakeSObj] = {}

    def add(self, comp: str, name: str, entry: str, obj=None, parent: _FakeSObj | None = None):
        if comp not in self.components:
            self.components[comp] = _FakeSObj(comp, comp, f"0:1:{len(self.components) + 1}")
            self.by_id[self.components[comp].GetID()] = self.components[comp]
        sobj = _FakeSObj(name, comp, entry, obj)
        self.by_id[entry] = sobj
        if parent is not None:
            parent.children.append(sobj)
        else:
            self.components[comp].children.append(sobj)
        return sobj

    def _remove(self, target: _FakeSObj):
        self.by_id.pop(target.GetID(), None)
        def prune(node):
            node.children = [c for c in node.children if c is not target]
            for c in node.children:
                prune(c)
        for comp in self.components.values():
            prune(comp)

    def NewBuilder(self):
        return _FakeBuilder(self)

    def FindComponent(self, comp: str):
        return self.components.get(comp)

    def FindObjectID(self, entry: str):
        return self.by_id.get(entry)

    def FindObjectByName(self, name: str, comp: str):
        root = self.components.get(comp)
        if root is None:
            return []
        found = []
        def walk(node):
            for c in node.children:
                if c.GetName() == name:
                    found.append(c)
                walk(c)
        walk(root)
        return found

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


class _FakeGeomShape:
    def __init__(self, tag="solid"):
        self.tag = tag

    def GetShapeType(self):
        return "SOLID"


def _make_geom_backend():
    study = _FakeStudy()
    entries: dict[int, str] = {}

    def object_to_id(obj):
        return entries.get(id(obj), "")

    def find_object(name, component=None):
        comps = [component] if component else list(study.components)
        for c in comps:
            hits = study.FindObjectByName(name, c)
            if hits:
                return hits[0].GetObject()
        raise LookupError(f"no study object named {name!r}")

    salome = SimpleNamespace(myStudy=study, ObjectToID=object_to_id)
    counter = [0]

    def add_to_study(shape, name):
        counter[0] += 1
        entry = f"0:1:1:{counter[0]}"
        study.add("GEOM", name, entry, shape)
        entries[id(shape)] = entry
        return entry

    geompy = SimpleNamespace(
        ShapeType={"SOLID": 2, "FACE": 4, "EDGE": 6, "GROUP": 37},
        MakeBoxDXDYDZ=lambda dx, dy, dz: _FakeGeomShape(f"box({dx},{dy},{dz})"),
        MakeTranslation=lambda s, dx, dy, dz: _FakeGeomShape(f"tr({s.tag})"),
        BoundingBox=lambda s, *a: (0.0, 10.0, 0.0, 20.0, 0.0, 30.0),
        CheckShape=lambda s, *a: (True, "valid"),
        NumberOfFaces=lambda s: 6,
        BasicProperties=lambda s: (0.0, 600.0, 1000.0),
        addToStudy=add_to_study,
    )
    b = HeadlessBackend(build_namespace=lambda live: {
        "salome": salome, "geompy": geompy, "smesh": object(), "find_object": find_object,
    })
    b.begin_session("r1")
    return b, study, entries, add_to_study


# ---------------------------------------------------------------------------
# 1. Validation & agent_server backend / Core
# ---------------------------------------------------------------------------
def test_validate_study_name():
    assert validate_study_name("  Pièce principale  ") == "Pièce principale"
    assert validate_study_name("Maillage_1 (final)") == "Maillage_1 (final)"
    for bad in ("", "   ", "a\nb", "a\tb", "a/b", 42, None):
        with pytest.raises(ValueError):
            validate_study_name(bad)


def test_backend_owned_names_inventory_forget_display_and_fallback_rename():
    b, study, entries, add_to_study = _make_geom_backend()
    # Pre-existing (foreign) GEOM object & owned session GEOM object
    legacy = _FakeGeomShape("legacy")
    add_to_study(legacy, "LegacyBox")
    owned = _FakeGeomShape("owned")
    add_to_study(owned, "box_1")
    b.geom_bindings["box_1"] = owned
    b.study_names["box_1"] = "Chassis"
    study.FindObjectByName("box_1", "GEOM")[0]._name = "Chassis"

    # Owned set tracks BOTH canonical handle and display name; foreign stays unowned
    assert "box_1" in _owned_names(b) and "Chassis" in _owned_names(b)
    assert "LegacyBox" not in _owned_names(b)

    inv = {o["name"]: o for o in list_study_inventory(b)}
    assert inv["Chassis"]["owned"] is True
    assert inv["LegacyBox"]["owned"] is False

    # display / hide work by handle AND display name on owned, and work on foreign too
    shown, hidden = [], []
    r_disp = display_names(b.namespace, ["box_1", "LegacyBox"],
                           lambda e: shown.append(e), study_names=b.study_names)
    assert r_disp["ok"] and r_disp["shown"] == ["box_1", "LegacyBox"]
    r_hide = hide_names(b.namespace, ["Chassis"],
                        lambda e: hidden.append(e), study_names=b.study_names)
    assert r_hide["ok"] and r_hide["hidden"] == ["Chassis"]
    assert len(shown) == 2 and len(hidden) == 1

    # forget_names skips foreign objects (ownership invariant!) and removes owned by display name
    r_fgt = forget_names(b.namespace, b.geom_bindings, ["LegacyBox", "Chassis"],
                         owned=_owned_names(b), study_names=b.study_names)
    assert r_fgt["removed"] == ["Chassis"]
    assert study.FindObjectByName("LegacyBox", "GEOM")
    assert not study.FindObjectByName("Chassis", "GEOM")
    assert "box_1" not in b.geom_bindings and "box_1" not in b.study_names

    # rename_in_study fallback: disambiguation by visibility, collision, missing
    study.add("SMESH", "Sub_1", "0:1:3:1", object())
    r = rename_in_study(b, "Sub_1", "SousMaillage", component="SMESH")
    assert r["ok"] and r["new_name"] == "SousMaillage" and r["component"] == "SMESH"

    # Duplicate across two components: visible one wins
    s1 = study.add("GEOM", "Dup", "0:1:1:9", _FakeGeomShape("d1"))
    s2 = study.add("SMESH", "Dup", "0:1:3:9", object())
    r_amb = rename_in_study(b, "Dup", "DupNew", is_visible=lambda e: e == s2.GetID())
    assert r_amb["ok"] and r_amb["component"] == "SMESH"
    assert s1.GetName() == "Dup" and s2.GetName() == "DupNew"

    # Collision & missing
    r_col = rename_in_study(b, "Dup", "LegacyBox", component="GEOM")
    assert not r_col["ok"] and "already exists" in r_col["error"]
    r_miss = rename_in_study(b, "Ghost", "NewGhost")
    assert not r_miss["ok"] and "no study object" in r_miss["error"]

    # evict_stale_geom drops stale study_names
    gone = SimpleNamespace(_non_existent=lambda: True)
    b.geom_bindings["stale_1"] = gone
    b.study_names["stale_1"] = "StaleDisplay"
    evict_stale_geom(b)
    assert "stale_1" not in b.geom_bindings and "stale_1" not in b.study_names


def test_core_rename_command_syncs_shaperstudy(monkeypatch):
    synced = []
    monkeypatch.setattr("executor.shaper.sync_rename", lambda b, o, n: synced.append((o, n)))
    b, study, _, _ = _make_geom_backend()
    study.add("SHAPERSTUDY", "Extrusion_1", "0:1:2:1", object())
    core = Core(b)
    core.handle({"cmd": "hello", "run_id": "r1", "token": "t"})
    reply = core.handle({"cmd": "rename", "old_name": "Extrusion_1", "new_name": "Corps"})
    assert reply["ok"] and reply["component"] == "SHAPERSTUDY"
    assert synced == [("Extrusion_1", "Corps")]


# ---------------------------------------------------------------------------
# 2. GEOM rename_object (session + foreign)
# ---------------------------------------------------------------------------
def test_geom_rename_session_and_foreign_objects():
    b, study, _, add_to_study = _make_geom_backend()
    # Session box
    r_box = geom_call(b, "make_box", {"dx": 10, "dy": 20, "dz": 30})
    assert r_box["ok"]
    var = r_box["records"][0]["out_vars"][0]

    # Rename session box
    r_ren = geom_call(b, "rename_object", {"name": var, "new_name": "Chassis"})
    assert r_ren["ok"] and r_ren["foreign"] is False and r_ren["name"] == var
    assert b.study_names[var] == "Chassis"
    assert study.FindObjectByName("Chassis", "GEOM")

    # get_shape resolves display alias back to canonical ref (not foreign study lookup!)
    obj, ref = get_shape(b, "Chassis")
    assert obj is b.geom_bindings[var] and ref == {"kind": "ref", "value": var}

    # list_study_objects includes display_names mapping; check_results accepts renamed handle/display
    r_ls = geom_call(b, "list_study_objects", {})
    assert r_ls["display_names"] == {var: "Chassis"}
    assert geom_check(b, ["Chassis"])["Chassis"]["status"] == "ok"

    # Collision rejected
    legacy = _FakeGeomShape("legacy")
    add_to_study(legacy, "LegacyBox")
    r_col = geom_call(b, "rename_object", {"name": var, "new_name": "LegacyBox"})
    assert not r_col["ok"] and "already exists" in r_col["error"]

    # Rename foreign GEOM box -> find_object(..., "GEOM"), keep=True, stays unowned
    r_for = geom_call(b, "rename_object", {"name": "LegacyBox", "new_name": "Boite"})
    assert r_for["ok"] and r_for["foreign"] is True and r_for["name"] == "Boite"
    assert r_for["records"][0]["keep"] is True
    assert 'find_object("LegacyBox", "GEOM")' in r_for["records"][0]["code"]
    assert "LegacyBox" not in b.geom_bindings and "Boite" not in b.geom_bindings
    assert "Boite" not in _owned_names(b)
    assert study.FindObjectByName("Boite", "GEOM")
    assert geom_check(b, ["Boite"])["Boite"]["status"] == "ok"

    # Standalone script compiles cleanly for both session + foreign renames
    g = BuildGraph()
    g.requests = ["build and rename"]
    bid = g.add_block(0, "stage 1/1: geom", "geom", [var])
    g.append(bid, "make_box", {"dx": 10, "dy": 20, "dz": 30}, r_box["records"], 0, module="geom")
    g.append(bid, "rename_object", {"name": var, "new_name": "Chassis"}, r_ren["records"], 0, module="geom")
    g.append(bid, "rename_object", {"name": "LegacyBox", "new_name": "Boite"}, r_for["records"], 0, module="geom")
    script = render_script(g, "r1")
    assert f"SetName(salome.myStudy.FindObjectID(salome.ObjectToID({var})), 'Chassis')" in script
    assert 'find_object("LegacyBox", "GEOM")' in script
    assert "# note: references pre-existing objects in the open study" in script
    compile(script, "result.py", "exec")


# ---------------------------------------------------------------------------
# 3. SHAPER rename_object (session + foreign, single & multi-result)
# ---------------------------------------------------------------------------
def _make_shaper_backend(monkeypatch, *, foreign_feats=(), session_objs=()):
    study = _FakeStudy()
    salome = SimpleNamespace(myStudy=study)
    b = HeadlessBackend(build_namespace=lambda live: {"salome": salome})
    b.begin_session("r1")

    feats = list(foreign_feats)
    pdoc = SimpleNamespace(
        allFeatures=lambda: list(feats),
        removeFeature=lambda f: feats.remove(f) if f in feats else None,
        isOpened=lambda: True,
    )
    fake_model = SimpleNamespace(
        do=lambda: None,
        begin=lambda: None,
        end=lambda: None,
        publishToShaperStudy=lambda: None,
        moduleDocument=lambda: SimpleNamespace(removeFeature=lambda f: None),
    )
    ns = {"model": fake_model, "shaper_doc": pdoc}
    exec(sh_state.NAME_HELPER, ns)
    exec(sh_state.RENAME_IN_PART_HELPER, ns)

    st = sh_state.ShaperState(ns)
    for var, kind, feat in session_objs:
        st.objects[var] = kind
        st.ns[var] = SimpleNamespace(feature=lambda f=feat: f, results=lambda f=feat: f.results())
        feats.append(feat)
    if foreign_feats:
        st.attached_part = "Part_1"
        sh_state._index_part_features(st, pdoc)
    b.__dict__["shaper_state"] = st

    monkeypatch.setattr(sh_state, "model", lambda: fake_model)
    monkeypatch.setattr(sh_state, "publish_study", lambda ex: None)
    monkeypatch.setattr("executor.shaper.queries.publish_study", lambda ex: None)
    monkeypatch.setattr(sh_state, "_hide", lambda fs: None)
    monkeypatch.setattr(sh_state, "measure", lambda ex, n: {
        "valid": True, "size": [10.0, 10.0, 10.0], "volume": 1000.0, "area": 600.0, "faces": 6})
    return b, st, study, pdoc


def test_shaper_rename_session_and_foreign_objects(monkeypatch):
    # Session object + foreign single-result + foreign multi-result
    sess_res = _FakeShaperResult("box_1")
    sess_feat = _FakeShaperFeat("Box", "box_1", [sess_res])
    for_single_res = _FakeShaperResult("UserBox")
    for_single_feat = _FakeShaperFeat("Box", "UserBox", [for_single_res])
    for_m1 = _FakeShaperResult("Partition_1_1")
    for_m2 = _FakeShaperResult("Partition_1_2")
    for_multi_feat = _FakeShaperFeat("Partition", "Partition_1", [for_m1, for_m2])

    b, st, study, _ = _make_shaper_backend(
        monkeypatch,
        foreign_feats=[for_single_feat, for_multi_feat],
        session_objs=[("box_1", "solid", sess_feat)],
    )
    study.add("SHAPERSTUDY", "box_1", "0:1:2:1", object())
    study.add("SHAPERSTUDY", "UserBox", "0:1:2:2", object())
    study.add("SHAPERSTUDY", "Partition_1_2", "0:1:2:3", object())

    # 1. Rename session SHAPER box
    r1 = shaper_rename(b, {"name": "box_1", "new_name": "Plaque"})
    assert r1["ok"] and r1["foreign"] is False and r1["name"] == "box_1"
    assert sess_feat.data().name() == "Plaque" and sess_res.data().name() == "Plaque"
    assert st.display_names["box_1"] == "Plaque" and b.study_names["box_1"] == "Plaque"
    assert study.FindObjectByName("Plaque", "SHAPERSTUDY")
    assert "Plaque" in _owned_names(b)
    assert sh_state.check_results(b, ["Plaque"])["Plaque"]["status"] == "ok"

    # 2. Rename foreign single-result feature -> updates both feat & result, stays foreign
    r2 = shaper_rename(b, {"name": "UserBox", "new_name": "Corps"})
    assert r2["ok"] and r2["foreign"] is True and r2["name"] == "Corps"
    assert for_single_feat.data().name() == "Corps" and for_single_res.data().name() == "Corps"
    assert "Corps" in st.foreign and "UserBox" not in st.foreign
    assert "Corps" not in _owned_names(b)
    assert study.FindObjectByName("Corps", "SHAPERSTUDY")
    assert any(rec["fn"] == "AttachPart" for rec in r2["records"])
    assert any("_rename_in_part(shaper_doc, 'UserBox', 'Corps')" in rec["code"]
               and rec.get("keep") for rec in r2["records"])
    assert sh_state.check_results(b, ["Corps"])["Corps"]["status"] == "ok"

    # 3. Rename one result of a multi-result foreign feature -> leaves sibling & feature intact
    r3 = shaper_rename(b, {"name": "Partition_1_2", "new_name": "MoitieB"})
    assert r3["ok"] and r3["foreign"] is True
    assert for_m2.data().name() == "MoitieB"
    assert for_m1.data().name() == "Partition_1_1"
    assert for_multi_feat.data().name() == "Partition_1"

    # 4. forget() removes renamed session object (incl. SHAPERSTUDY entry) and skips foreign!
    gone = sh_state.forget(b, ["Plaque", "Corps"])
    assert gone == ["Plaque"]
    assert "Corps" in st.objects and "Corps" in st.foreign
    assert not study.FindObjectByName("Plaque", "SHAPERSTUDY")
    assert study.FindObjectByName("Corps", "SHAPERSTUDY")

    # 5. Standalone script for foreign-only SHAPER rename compiles cleanly & includes helper
    g = BuildGraph()
    g.requests = ["rename foreign shaper"]
    bid = g.add_block(0, "stage 1/1: shaper", "shaper", [])
    g.append(bid, "rename_object", {"name": "UserBox", "new_name": "Corps"},
             r2["records"], 0, module="shaper")
    script = render_script(g, "r1")
    assert "def _rename_in_part(" in script
    assert "shaper_doc = _attach_part('Part_1')" in script
    assert "_rename_in_part(shaper_doc, 'UserBox', 'Corps')" in script
    compile(script, "result.py", "exec")


# ---------------------------------------------------------------------------
# 4. SMESH rename_object (session, foreign, geometry-less mesh, mesh group,
#    meshing a renamed SHAPER shape)
# ---------------------------------------------------------------------------
class _FakeMeshGroup:
    def __init__(self, name: str, gtype: str = "FACE"):
        self._name = name
        self._type = gtype

    def GetName(self):
        return self._name

    def SetName(self, n: str):
        self._name = n

    def GetType(self):
        return self._type


class _FakeMeshWrapper:
    def __init__(self, name: str, groups=None, has_shape: bool = True, shape=None, submeshes=()):
        self._name = name
        self._groups = list(groups or [])
        self._has_shape = has_shape
        self._shape = shape
        self.mesh_core = SimpleNamespace(name=name, GetSubMeshes=lambda: list(submeshes))

    def GetMesh(self):
        return self.mesh_core

    def GetGroups(self):
        return list(self._groups)

    def HasShapeToMesh(self):
        return self._has_shape

    def GetShape(self):
        return self._shape

    def NbNodes(self):
        return 120

    def NbElements(self):
        return 240

    def NbVolumes(self):
        return 200

    def NbFaces(self):
        return 40

    def NbEdges(self):
        return 0

    def NbTriangles(self):
        return 40

    def NbQuadrangles(self):
        return 0

    def NbTetras(self):
        return 200

    def NbHexas(self):
        return 0

    def NbPrisms(self):
        return 0

    def NbPyramids(self):
        return 0

    def NbPolyhedrons(self):
        return 0


def test_smesh_rename_session_foreign_imported_mesh_and_groups(monkeypatch):
    monkeypatch.setattr("executor.smesh.compute.measure_mesh", lambda ex, m: {
        "nodes": 120, "edges": 0, "faces": 40, "volumes": 200, "triangles": 40,
        "quadrangles": 0, "tetra": 200, "hexa": 0, "prism": 0, "pyramid": 0,
        "polyhedra": 0, "volume": 1000.0, "area": 600.0, "quality": {}, "errors": [], "groups": {}})
    study = _FakeStudy()
    salome = SimpleNamespace(myStudy=study)
    set_names = []

    class _FakeSmesh:
        def SetName(self, obj, new_name):
            set_names.append((obj, new_name))
            if hasattr(obj, "name"):
                obj.name = new_name
            elif hasattr(obj, "SetName"):
                obj.SetName(new_name)

        def RemoveMesh(self, m):
            pass

        def GetVolume(self, m):
            return 1000.0

        def GetArea(self, m):
            return 600.0

    smesh = _FakeSmesh()
    b = HeadlessBackend(build_namespace=lambda live: {"salome": salome, "smesh": smesh})
    b.begin_session("r1")

    sess_grp = _FakeMeshGroup("inlet")
    sess_mesh = _FakeMeshWrapper("mesh_1", groups=[sess_grp])
    for_grp = _FakeMeshGroup("Wall")
    for_mesh = _FakeMeshWrapper("ImportedMesh", groups=[for_grp], has_shape=False)

    st = SmeshState({"salome": salome, "smesh": smesh,
                     "mesh_1": sess_mesh, "mesh_1_inlet": sess_grp,
                     "_mesh_ImportedMesh": for_mesh})
    m1 = MeshInfo(shape="box_1", owner="geom")
    m1.groups = {"inlet": "FACE"}
    st.meshes["mesh_1"] = m1
    m2 = MeshInfo(
        shape="", owner="foreign", foreign=True, mesh_obj=for_mesh,
        var="_mesh_ImportedMesh", initial_name="ImportedMesh", has_shape=False,
    )
    m2.groups = {"Wall": "FACE"}
    st.meshes["ImportedMesh"] = m2
    b.__dict__["smesh_state"] = st

    # 1. Session mesh rename
    r_sm = smesh_call(b, "rename_object", {"name": "mesh_1", "new_name": "Maillage_Fin"})
    assert r_sm["ok"] and r_sm["foreign"] is False and r_sm["name"] == "mesh_1"
    assert st.display_names["mesh_1"] == "Maillage_Fin"
    assert b.study_names["mesh_1"] == "Maillage_Fin"
    assert smesh_check(b, ["Maillage_Fin"])["Maillage_Fin"]["status"] == "ok"

    # 2. Session mesh group rename
    r_sg = smesh_call(b, "rename_object", {"name": "inlet", "new_name": "Entree", "mesh": "Maillage_Fin"})
    assert r_sg["ok"] and r_sg["foreign"] is False and sess_grp.GetName() == "Entree"

    # 3. Geometry-less foreign mesh rename + second rename -> AttachMesh keeps initial_name & deduplicates
    r_fm1 = smesh_call(b, "rename_object", {"name": "ImportedMesh", "new_name": "Mesh_CFD"})
    assert r_fm1["ok"] and r_fm1["foreign"] is True and r_fm1["name"] == "Mesh_CFD"
    assert "Mesh_CFD" in st.meshes and "ImportedMesh" not in st.meshes
    assert st.meshes["Mesh_CFD"].initial_name == "ImportedMesh"
    assert r_fm1["records"][0]["fn"] == "AttachMesh"
    assert 'find_object("ImportedMesh", "SMESH")' in r_fm1["records"][0]["code"]
    assert r_fm1["records"][1]["keep"] is True

    r_fm2 = smesh_call(b, "rename_object", {"name": "Mesh_CFD", "new_name": "Mesh_CFD_v2"})
    assert r_fm2["ok"] and r_fm2["foreign"] is True
    assert 'find_object("ImportedMesh", "SMESH")' in r_fm2["records"][0]["code"]

    # 4. Foreign mesh group rename -> GetGroups() loop + keep=True
    r_fg = smesh_call(b, "rename_object", {"name": "Wall", "new_name": "Paroi", "mesh": "Mesh_CFD_v2"})
    assert r_fg["ok"] and r_fg["foreign"] is True and for_grp.GetName() == "Paroi"
    assert "Paroi" in st.meshes["Mesh_CFD_v2"].groups and "Wall" not in st.meshes["Mesh_CFD_v2"].groups
    assert "GetGroups()" in r_fg["records"][-1]["code"] and r_fg["records"][-1]["keep"] is True

    # Script deduplicates AttachMesh across both foreign renames + group rename
    g = BuildGraph()
    g.requests = ["rename foreign mesh and group"]
    bid = g.add_block(0, "stage 1/1: smesh", "smesh", [])
    g.append(bid, "rename_object", {"name": "ImportedMesh", "new_name": "Mesh_CFD"},
             r_fm1["records"], 0, module="smesh")
    g.append(bid, "rename_object", {"name": "Mesh_CFD", "new_name": "Mesh_CFD_v2"},
             r_fm2["records"], 0, module="smesh")
    g.append(bid, "rename_object", {"name": "Wall", "new_name": "Paroi", "mesh": "Mesh_CFD_v2"},
             r_fg["records"], 0, module="smesh")
    script = render_script(g, "r1")
    assert script.count('_mesh_ImportedMesh = smesh.Mesh(find_object("ImportedMesh", "SMESH"))') == 1
    assert "smesh.SetName(_mesh_ImportedMesh.GetMesh(), 'Mesh_CFD_v2')" in script
    assert "_g.SetName('Paroi')" in script
    compile(script, "result.py", "exec")


def test_smesh_shape_ref_uses_renamed_shaper_display_name():
    b = HeadlessBackend(build_namespace=lambda live: {"salome": SimpleNamespace(myStudy=_FakeStudy())})
    b.begin_session("r1")
    b.__dict__["smesh_state"] = SmeshState({})
    sh = sh_state.ShaperState({})
    sh.objects["box_1"] = "solid"
    sh.display_names["box_1"] = "Chassis"
    b.__dict__["shaper_state"] = sh
    expr, owner = shape_ref(b, "box_1")
    assert owner == "shaper"
    assert expr == '_shaper_shape("Chassis")'


# ---------------------------------------------------------------------------
# 5. Replay: Undo / Redo / Rebuild for session & foreign renames
# ---------------------------------------------------------------------------
def test_replay_undo_redo_and_rebuild_on_session_and_foreign_renames():
    calls = []
    forgotten = []

    class _ReplayClient:
        def call_tool(self, name, args, module=None, pin=None):
            module = module or "geom"
            calls.append((module, name, dict(args)))
            if name == "make_box":
                return {"ok": True, "records": [{
                    "fn": "MakeBoxDXDYDZ", "out_vars": ["box_1"], "publish": ["box_1"],
                    "args": [{"kind": "literal", "value": args["dx"]},
                             {"kind": "literal", "value": args["dy"]},
                             {"kind": "literal", "value": args["dz"]}],
                }]}
            if name == "rename_object" and args["name"] == "box_1":
                return {"ok": True, "name": "box_1", "old_name": "box_1",
                        "new_name": args["new_name"], "foreign": False,
                        "records": [{
                            "fn": "SetName", "emit": "stmt", "out_vars": [], "publish": None,
                            "recv": "box_1", "args": [{"kind": "expr", "value": "", "refs": ["box_1"]}],
                            "code": f"salome.myStudy.NewBuilder().SetName(salome.myStudy.FindObjectID(salome.ObjectToID(box_1)), {args['new_name']!r})",
                        }]}
            if name == "rename_object":
                return {"ok": True, "name": args["new_name"], "old_name": args["name"],
                        "new_name": args["new_name"], "foreign": True,
                        "records": [{
                            "fn": "SetName", "emit": "stmt", "out_vars": [], "publish": None,
                            "keep": True, "args": [],
                            "code": f"salome.myStudy.NewBuilder().SetName(salome.myStudy.FindObjectID(salome.ObjectToID(find_object({args['name']!r}, 'GEOM'))), {args['new_name']!r})",
                        }]}
            raise AssertionError((module, name, args))

        def forget(self, names):
            forgotten.extend(names)
            return {"ok": True, "removed": list(names)}

        def clear_study(self):
            return {"ok": True}

    client = _ReplayClient()
    g = BuildGraph()
    g.requests = ["build and rename"]
    b1 = g.add_block(0, "stage 1/1: geom", "geom", ["box_1"])
    r_box = client.call_tool("make_box", {"dx": 10, "dy": 20, "dz": 30}, module="geom")
    n_box = g.append(b1, "make_box", {"dx": 10, "dy": 20, "dz": 30}, r_box["records"], 0, module="geom")
    r_sr = client.call_tool("rename_object", {"name": "box_1", "new_name": "Chassis"}, module="geom")
    n_sr = g.append(b1, "rename_object", {"name": "box_1", "new_name": "Chassis"}, r_sr["records"], 0, module="geom")
    r_fr = client.call_tool("rename_object", {"name": "LegacyBox", "new_name": "Boite"}, module="geom")
    n_fr = g.append(b1, "rename_object", {"name": "LegacyBox", "new_name": "Boite"}, r_fr["records"], 0, module="geom")
    calls.clear()
    forgotten.clear()

    # 1. apply_edit on box_1 replays both box_1 and its session rename!
    g_edited, _ = apply_edit(client, g, n_box, "dx", 50)
    assert ("geom", "rename_object", {"name": "box_1", "new_name": "Chassis"}) in calls
    calls.clear()

    # 2. Undo (delete_node / sync) on foreign rename reverts Boite -> LegacyBox WITHOUT calling forget!
    snap_before = g_edited.to_dict()
    g_del, _ = apply_delete(client, g_edited, n_fr)
    assert ("geom", "rename_object", {"name": "Boite", "new_name": "LegacyBox"}) in calls
    assert "Boite" not in forgotten and "LegacyBox" not in forgotten
    calls.clear()

    # 3. Redo via sync() reapplies LegacyBox -> Boite
    g_redo = BuildGraph.from_dict(snap_before)
    g_synced = sync(client, g_del, g_redo)
    assert ("geom", "rename_object", {"name": "LegacyBox", "new_name": "Boite"}) in calls
    calls.clear()

    # 4. rebuild_all reverts foreign rename before clearing & replaying
    rebuild_all(client, g_synced)
    rev_idx = calls.index(("geom", "rename_object", {"name": "Boite", "new_name": "LegacyBox"}))
    rep_idx = calls.index(("geom", "rename_object", {"name": "LegacyBox", "new_name": "Boite"}))
    assert rev_idx < rep_idx


# ---------------------------------------------------------------------------
# 6. AmendSession & ToolSpecialist
# ---------------------------------------------------------------------------
def test_amend_routes_session_and_existing_study_objects_and_annotates_snapshot():
    class _AmendClient:
        def __init__(self):
            self.calls = []

        def list_tools(self, module=None):
            return {"tools": [], "module": module or "geom"}

        def call_tool(self, name, args, module=None):
            self.calls.append((module or "geom", name, dict(args)))
            if name == "measure":
                return {"ok": True, "measurements": {
                    "box_1": {"bbox": [0, 10, 0, 10, 0, 10], "size": [10, 10, 10],
                              "centre": [5, 5, 5], "area": 600, "volume": 1000, "faces": 6}}}
            if name == "rename_object":
                is_for = args["name"] != "box_1"
                rec = {"fn": "SetName", "emit": "stmt", "out_vars": [], "publish": None,
                       "recv": None if is_for else "box_1", "keep": is_for, "args": [],
                       "code": f"# rename {args['name']} -> {args['new_name']}"}
                return {"ok": True, "name": args["new_name"] if is_for else "box_1",
                        "old_name": args["name"], "new_name": args["new_name"],
                        "foreign": is_for, "records": [rec]}
            return {"ok": True, "records": []}

        def rename(self, old_name, new_name, component=None):
            self.calls.append(("study", "rename", {"old_name": old_name, "new_name": new_name,
                                                   "component": component}))
            return {"ok": True, "old_name": old_name, "new_name": new_name,
                    "component": component or "SMESH", "entry": "0:1:3:9"}

    g = BuildGraph()
    g.requests = ["make a box"]
    b1 = g.add_block(0, "stage 1/1: geom", "geom", ["box_1"])
    g.append(b1, "make_box", {"dx": 10, "dy": 10, "dz": 10},
             [{"fn": "MakeBoxDXDYDZ", "out_vars": ["box_1"], "publish": ["box_1"],
               "args": [{"kind": "literal", "value": 10}] * 3}], 0, module="geom")

    existing = [
        {"name": "LegacyBox", "component": "GEOM", "kind": "SOLID", "parent": None, "visible": True, "owned": False},
        {"name": "Extrusion_1", "component": "SHAPERSTUDY", "kind": "SOLID", "parent": None, "visible": True, "owned": False},
        {"name": "Mesh_1", "component": "SMESH", "kind": "mesh", "parent": None, "visible": True, "owned": False},
        {"name": "Inlet", "component": "SMESH", "kind": "mesh_group", "parent": "Mesh_1", "visible": None, "owned": False},
        {"name": "Sub_1", "component": "SMESH", "kind": "submesh", "parent": "Mesh_1", "visible": None, "owned": False},
    ]
    client = _AmendClient()
    sess = AmendSession(g, client, turn=1, module="geom", existing_study=existing)

    # 1. Session object -> geom.rename_object, snapshot shows [named 'Chassis']
    r1 = sess.execute(client, "rename_object", {"name": "box_1", "new_name": "Chassis"})
    assert r1["ok"] and client.calls[-1] == ("geom", "rename_object", {"name": "box_1", "new_name": "Chassis"})
    assert display_names_of(g) == {"box_1": "Chassis"}
    snap = _snapshot(client, g)
    assert "box_1 [named 'Chassis']" in snap

    # 2. Chained session rename by display name -> resolves canonical box_1
    r1b = sess.execute(client, "rename_object", {"name": "Chassis", "new_name": "Socle"})
    assert r1b["ok"] and client.calls[-1] == ("geom", "rename_object", {"name": "box_1", "new_name": "Socle"})

    # 3. Foreign GEOM / SHAPERSTUDY / SMESH mesh / SMESH mesh_group -> routed to module + recorded in graph
    assert sess.execute(client, "rename_object", {"name": "LegacyBox", "new_name": "Boite"})["ok"]
    assert client.calls[-1] == ("geom", "rename_object", {"name": "LegacyBox", "new_name": "Boite"})

    assert sess.execute(client, "rename_object", {"name": "Extrusion_1", "new_name": "Corps"})["ok"]
    assert client.calls[-1] == ("shaper", "rename_object", {"name": "Extrusion_1", "new_name": "Corps"})

    assert sess.execute(client, "rename_object", {"name": "Mesh_1", "new_name": "Maillage"})["ok"]
    assert client.calls[-1] == ("smesh", "rename_object", {"name": "Mesh_1", "new_name": "Maillage"})

    assert sess.execute(client, "rename_object", {"name": "Inlet", "new_name": "Entree"})["ok"]
    assert client.calls[-1] == ("smesh", "rename_object",
                                {"name": "Inlet", "new_name": "Entree", "mesh": "Maillage"})

    # 4. Submesh -> smesh.rename_object on its mesh, a step like the others
    nodes = len(sess.graph.nodes)
    assert sess.execute(client, "rename_object", {"name": "Sub_1", "new_name": "SousMaillage"})["ok"]
    assert client.calls[-1] == ("smesh", "rename_object",
                                {"name": "Sub_1", "new_name": "SousMaillage", "mesh": "Maillage"})
    assert len(sess.graph.nodes) == nodes + 1

    # 5. Another component -> live study only, and the reply says so
    r_o = sess.execute(client, "rename_object",
                       {"name": "Case", "new_name": "Run", "component": "FIELDS"})
    assert r_o["ok"] and r_o["in_script"] is False and "/undo" in r_o["note"]
    assert client.calls[-1] == ("study", "rename", {
        "old_name": "Case", "new_name": "Run", "component": "FIELDS"})


def test_tool_specialist_allows_rename_only_smesh_stage_without_computed_mesh():
    from salome_agent.specialists.smesh import SMESH_SPEC
    from salome_agent.specialists.tool_specialist import ToolSpecialist

    class _FakeLLM:
        def __init__(self):
            self.i = 0

        def chat(self, messages, tools=None, **kw):
            self.i += 1
            if self.i == 1:
                return {
                    "content": "",
                    "tool_calls": [{"id": "c1", "name": "rename_object",
                                    "args": {"name": "Mesh_1", "new_name": "Maillage"}}],
                }
            return {
                "content": "",
                "tool_calls": [{"id": "c2", "name": "finish_stage",
                                "args": {"result_names": ["Maillage"], "summary": "renamed"}}],
            }

    class _FakeClient:
        mode = "headless"

        def list_tools(self, module=None):
            return {"tools": [{"name": "rename_object", "description": "rename",
                               "parameters": {"type": "object", "properties": {}},
                               "category": "edit"}], "module": "smesh"}

        def call_tool(self, name, args, module=None):
            return {"ok": True, "name": "Maillage", "old_name": "Mesh_1", "new_name": "Maillage",
                    "foreign": True, "records": [{"fn": "SetName", "emit": "stmt", "out_vars": [],
                                                  "publish": None, "keep": True, "args": [],
                                                  "code": "smesh.SetName(m, 'Maillage')"}]}

        def check_results(self, names, module=None):
            return {"ok": True, "results": {
                "Maillage": {"status": "not_meshed", "detail": "0 elements"}}}

    spec_runner = ToolSpecialist(SMESH_SPEC)
    res = spec_runner.run(
        {"module": "smesh", "description": "rename Mesh_1 to Maillage"},
        _FakeLLM(),
        _FakeClient(),
        iteration_cap=5,
        request="rename Mesh_1 to Maillage",
    )
    assert not res.get("fatal") and res["result_names"] == ["Maillage"]


# ---------------------------------------------------------------------------
# 7. Rebuilding steps that ran before a rename of a pre-existing object
# ---------------------------------------------------------------------------
class _BackendClient:
    """An executor client over a HeadlessBackend with the real GEOM tools."""

    def __init__(self, backend):
        self.b = backend

    def call_tool(self, name, args, pin=None, module=None):
        assert module in (None, "geom")
        return geom_call(self.b, name, args, pin=pin)

    def forget(self, names):
        return self.b.forget(names)


def _geom_conversation(*steps):
    """Run `steps` for real on a study holding the pre-existing `M` and `Y`."""
    b, study, _, add_to_study = _make_geom_backend()
    add_to_study(_FakeGeomShape("first"), "M")
    add_to_study(_FakeGeomShape("second"), "Y")
    client = _BackendClient(b)
    g = BuildGraph()
    g.requests = ["work on M"]
    bid = g.add_block(0, "stage 1/1: geom", "geom", [])
    for tool, args in steps:
        r = client.call_tool(tool, args)
        assert r["ok"], r
        g.append(bid, tool, args, r["records"], 0)

    def named(name):
        return [o.GetObject().tag for o in study.FindObjectByName(name, "GEOM")]

    return client, g, named


def _moved(g):
    return g.nodes["n1"].out_vars[0]


_MOVE_M = ("translate", {"shape": "M", "dx": 1, "dy": 0, "dz": 0})
_M_TO_N = ("rename_object", {"name": "M", "new_name": "N"})
_Y_TO_M = ("rename_object", {"name": "Y", "new_name": "M"})


def test_edit_of_a_step_before_a_rename_uses_the_object_that_had_the_name_then():
    client, g, named = _geom_conversation(_MOVE_M, _M_TO_N, _Y_TO_M)
    new, _ = apply_edit(client, g, "n1", "dx", 5)
    assert named(_moved(new)) == ["tr(first)"]
    assert named("N") == ["first"] and named("M") == ["second"] and named("Y") == []
    # result.py runs in order: the step looks M up before the renames
    script = render_script(new, "r1")
    assert script.index('find_object("M", "GEOM")') < script.index("'N')") < script.index("'M')")


def test_edit_before_a_rename_when_a_built_object_took_the_old_name():
    client, g, named = _geom_conversation(
        _MOVE_M, _M_TO_N, ("make_box", {"dx": 1, "dy": 1, "dz": 1}))
    box = g.nodes["n3"].out_vars[0]
    for name in ("Tmp", "M"):
        args = {"name": box, "new_name": name}
        r = client.call_tool("rename_object", args)
        assert r["ok"], r
        g.append("b1", "rename_object", args, r["records"], 0)
    new, _ = apply_edit(client, g, "n1", "dx", 5)
    assert named(_moved(new)) == ["tr(first)"]
    assert named("N") == ["first"] and named("M") == ["box(1.0,1.0,1.0)"]


def test_failed_edit_before_a_rename_puts_the_names_back():
    client, g, named = _geom_conversation(_MOVE_M, _M_TO_N, _Y_TO_M)
    with pytest.raises(ReplayFailed):
        apply_edit(client, g, "n1", "dx", "not a number")
    assert named(_moved(g)) == ["tr(first)"]
    assert named("N") == ["first"] and named("M") == ["second"] and named("Y") == []


def test_failed_edit_after_some_renames_ran_again_puts_the_names_back():
    client, g, named = _geom_conversation(
        _MOVE_M, _M_TO_N, _Y_TO_M,
        ("translate", {"shape": "N", "dx": 1, "dy": 0, "dz": 0}))
    broken = g.copy()
    broken.nodes["n4"].tool_args["dx"] = "not a number"
    broken.nodes["n1"].tool_args["dx"] = 5
    with pytest.raises(ReplayFailed):
        _swap(client, g, broken, ["n1", "n4"])
    assert named(_moved(g)) == ["tr(first)"]
    assert named(g.nodes["n4"].out_vars[0]) == ["tr(first)"]
    assert named("N") == ["first"] and named("M") == ["second"] and named("Y") == []


def test_undo_of_an_edit_before_a_rename():
    client, g, named = _geom_conversation(_MOVE_M, _M_TO_N, _Y_TO_M)
    edited, _ = apply_edit(client, g, "n1", "dx", 5)
    back = sync(client, current=edited, target=g)
    assert named(_moved(back)) == ["tr(first)"]
    assert named("N") == ["first"] and named("M") == ["second"]


def test_undo_of_an_edit_and_the_renames_that_followed_it():
    client, g, named = _geom_conversation(_MOVE_M, _M_TO_N, _Y_TO_M)
    before = g.copy()
    for nid in ("n2", "n3"):
        before.delete(nid)
    edited, _ = apply_edit(client, g, "n1", "dx", 5)
    back = sync(client, current=edited, target=before)
    assert named(_moved(back)) == ["tr(first)"]
    assert named("M") == ["first"] and named("Y") == ["second"] and named("N") == []


def test_edit_of_the_new_name_of_a_pre_existing_object():
    client, g, named = _geom_conversation(_MOVE_M, _M_TO_N)
    apply_edit(client, g, "n2", "new_name", "P")
    assert named("P") == ["first"] and named("N") == [] and named("M") == []


def test_rebuild_all_when_a_built_object_took_the_old_name():
    client, g, named = _geom_conversation(
        _MOVE_M, _M_TO_N, ("make_box", {"dx": 1, "dy": 1, "dz": 1}))
    args = {"name": g.nodes["n3"].out_vars[0], "new_name": "M"}
    r = client.call_tool("rename_object", args)
    g.append("b1", "rename_object", args, r["records"], 0)
    new = rebuild_all(client, g)
    assert named(_moved(new)) == ["tr(first)"]
    assert named("N") == ["first"] and named("M") == ["box(1.0,1.0,1.0)"]


def test_edit_with_only_renames_of_built_objects_makes_no_extra_call():
    client, g, named = _geom_conversation(
        ("make_box", {"dx": 1, "dy": 1, "dz": 1}), ("make_box", {"dx": 2, "dy": 2, "dz": 2}))
    args = {"name": g.nodes["n2"].out_vars[0], "new_name": "Lid"}
    g.append("b1", "rename_object", args, client.call_tool("rename_object", args)["records"], 0)
    calls = []
    real = client.call_tool
    client.call_tool = lambda name, *a, **k: calls.append(name) or real(name, *a, **k)
    apply_edit(client, g, "n1", "dx", 5)
    assert calls == ["make_box"]


@pytest.mark.parametrize("module", ["shaper", "smesh"])
def test_edit_before_a_rename_goes_to_the_module_of_each_step(module):
    objects = {"M": "first", "Y": "second"}
    used = []

    class _Client:
        def call_tool(self, name, args, pin=None, module=None):
            assert module == expected
            if args["name"] not in objects:
                return {"ok": False, "error": f"no object named {args['name']!r}"}
            if name == "rename_object":
                objects[args["new_name"]] = objects.pop(args["name"])
                return {"ok": True, "records": [{"code": "", "out_vars": [], "keep": True}]}
            used.append(objects[args["name"]])
            return {"ok": True, "records": [{"code": "", "out_vars": ["out_1"]}]}

        def forget(self, names):
            return {"ok": True}

    expected = module
    client = _Client()
    g = BuildGraph()
    bid = g.add_block(0, "s", module, [])
    for tool, args in (("use", {"name": "M", "size": 1}), _M_TO_N, _Y_TO_M):
        r = client.call_tool(tool, args, module=module)
        g.append(bid, tool, args, r["records"], 0, module=module)
    apply_edit(client, g, "n1", "size", 2)
    assert used == ["first", "first"]
    assert objects == {"N": "first", "M": "second"}


def test_edit_refused_when_the_user_reused_the_old_name_keeps_every_rename():
    client, g, named = _geom_conversation(
        _MOVE_M, _M_TO_N, ("rename_object", {"name": "Y", "new_name": "Q"}))
    client.b.namespace["geompy"].addToStudy(_FakeGeomShape("imported"), "M")
    with pytest.raises(ReplayFailed, match="'M' already exists"):
        apply_edit(client, g, "n1", "dx", 5)
    assert named("N") == ["first"] and named("Q") == ["second"] and named("M") == ["imported"]
    assert named(_moved(g)) == ["tr(first)"]


def test_edit_before_a_rename_whose_new_name_had_spaces_around_it():
    client, g, named = _geom_conversation(
        _MOVE_M, ("rename_object", {"name": "M", "new_name": " N "}))
    new, _ = apply_edit(client, g, "n1", "dx", 5)
    assert named(_moved(new)) == ["tr(first)"] and named("N") == ["first"]


# ---------------------------------------------------------------------------
# 8. A name given by a rename may belong to something else too
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("by_new_name", [False, True])
def test_forget_of_a_renamed_shape_leaves_a_later_object_of_that_name(by_new_name):
    b, study, _, add_to_study = _make_geom_backend()
    box = geom_call(b, "make_box", {"dx": 1, "dy": 1, "dz": 1})["records"][0]["out_vars"][0]
    assert geom_call(b, "rename_object", {"name": box, "new_name": "Lid"})["ok"]
    imported = _FakeGeomShape("imported")
    add_to_study(imported, "Lid")
    r = b.forget(["Lid" if by_new_name else box])
    assert r["removed"]
    assert [o.GetObject() for o in study.FindObjectByName("Lid", "GEOM")] == [imported]
    assert box not in b.geom_bindings and box not in b.study_names


@pytest.mark.parametrize("by_new_name", [False, True])
def test_forget_of_a_renamed_shaper_object_leaves_the_geom_object_of_that_name(by_new_name):
    b, study, _, add_to_study = _make_geom_backend()
    b.shaper_state = SimpleNamespace(objects={"ext_1": "solid"}, display_names={"ext_1": "Body"})
    b.study_names["ext_1"] = "Body"
    study.add("SHAPERSTUDY", "Body", "0:1:2:1", object())
    add_to_study(_FakeGeomShape("user"), "Body")
    b.forget(["Body" if by_new_name else "ext_1"])
    assert study.FindObjectByName("Body", "GEOM")
    assert not study.FindObjectByName("Body", "SHAPERSTUDY")


def test_geom_rename_refuses_the_handle_of_another_shape():
    b, _, _, add_to_study = _make_geom_backend()
    first = geom_call(b, "make_box", {"dx": 1, "dy": 1, "dz": 1})["records"][0]["out_vars"][0]
    second = geom_call(b, "make_box", {"dx": 2, "dy": 2, "dz": 2})["records"][0]["out_vars"][0]
    assert geom_call(b, "rename_object", {"name": second, "new_name": "Lid"})["ok"]
    add_to_study(_FakeGeomShape("user"), "Mine")
    for name in (first, "Mine"):
        r = geom_call(b, "rename_object", {"name": name, "new_name": second})
        assert not r["ok"] and "already" in r["error"]
    # its own handle is free to take back
    assert geom_call(b, "rename_object", {"name": "Lid", "new_name": second})["ok"]


def test_smesh_rename_refuses_the_handle_of_another_mesh():
    b, _, _, _ = _make_geom_backend()
    smesh = SimpleNamespace(SetName=lambda obj, name: None)
    st = SmeshState({"smesh": smesh, "mesh_1": _FakeMeshWrapper("mesh_1"),
                     "mesh_2": _FakeMeshWrapper("mesh_2")})
    st.meshes = {"mesh_1": MeshInfo(shape="a", owner="geom"),
                 "mesh_2": MeshInfo(shape="b", owner="geom")}
    b.__dict__["smesh_state"] = st
    assert smesh_call(b, "rename_object", {"name": "mesh_2", "new_name": "Fine"})["ok"]
    r = smesh_call(b, "rename_object", {"name": "mesh_1", "new_name": "mesh_2"})
    assert not r["ok"] and "already" in r["error"]
    assert smesh_call(b, "rename_object", {"name": "Fine", "new_name": "mesh_2"})["ok"]


def test_shaper_rename_refuses_the_handle_of_another_object(monkeypatch):
    b, *_ = _make_shaper_backend(monkeypatch, session_objs=[
        (n, "solid", _FakeShaperFeat("Extrusion", n, [_FakeShaperResult(n)]))
        for n in ("ext_1", "ext_2")])
    assert shaper_rename(b, {"name": "ext_2", "new_name": "Lid"})["ok"]
    with pytest.raises(ValueError, match="already"):
        shaper_rename(b, {"name": "ext_1", "new_name": "ext_2"})
    assert shaper_rename(b, {"name": "Lid", "new_name": "ext_2"})["ok"]


# ---------------------------------------------------------------------------
# 9. Sub-meshes, and objects of other components
# ---------------------------------------------------------------------------
def _mesh_with_submeshes(*names, foreign=True):
    b, study, _, _ = _make_geom_backend()
    salome = b.namespace["salome"]
    subs = [SimpleNamespace(tag=n) for n in names]
    ids = {id(s): f"0:1:3:1:{i}" for i, s in enumerate(subs)}
    for s in subs:
        study.add("SMESH", s.tag, ids[id(s)], s)
    salome.ObjectToID = lambda o: ids.get(id(o), "")

    def set_name(obj, name):
        study.FindObjectID(ids[id(obj)])._name = name

    mesh = _FakeMeshWrapper("M1", submeshes=subs)
    st = SmeshState({"salome": salome, "smesh": SimpleNamespace(SetName=set_name), "M1": mesh})
    st.meshes["M1"] = MeshInfo(shape="", owner="foreign", foreign=foreign, mesh_obj=mesh,
                               var="M1", initial_name="M1")
    b.__dict__["smesh_state"] = st
    return b, study


@pytest.mark.parametrize("foreign", [True, False])
def test_smesh_rename_of_a_submesh_is_a_step_that_can_be_undone(foreign):
    b, study = _mesh_with_submeshes("Sub_1", "Sub_2", foreign=foreign)
    r = smesh_call(b, "rename_object", {"name": "Sub_1", "new_name": "Inlet", "mesh": "M1"})
    assert r["ok"] and r["old_name"] == "Sub_1" and r["foreign"] is foreign
    assert bool(r["records"][-1].get("keep")) is foreign and r["records"][-1]["recv"] == "M1"
    assert study.FindObjectByName("Inlet", "SMESH") and study.FindObjectByName("Sub_2", "SMESH")
    assert not study.FindObjectByName("Sub_1", "SMESH")
    assert smesh_call(b, "rename_object", {"name": "Inlet", "new_name": "Sub_1", "mesh": "M1"})["ok"]
    assert study.FindObjectByName("Sub_1", "SMESH")


def test_smesh_rename_refuses_one_of_two_submeshes_of_the_same_name():
    b, study = _mesh_with_submeshes("Sub_1", "Sub_1")
    r = smesh_call(b, "rename_object", {"name": "Sub_1", "new_name": "Inlet", "mesh": "M1"})
    assert not r["ok"] and "2 sub-meshes" in r["error"]
    assert len(study.FindObjectByName("Sub_1", "SMESH")) == 2


def test_rename_outside_the_cad_components_needs_the_component():
    b, study, _, _ = _make_geom_backend()
    study.add("FIELDS", "Case", "0:1:9:1", object())
    r = rename_in_study(b, "Case", "Run")
    assert not r["ok"] and "component" in r["error"]
    assert study.FindObjectByName("Case", "FIELDS")
    r = rename_in_study(b, "Case", "Run", component="FIELDS")
    assert r["ok"] and study.FindObjectByName("Run", "FIELDS")


def test_forget_of_a_renamed_geom_group_of_smesh_removes_it_from_the_study():
    b, study, _, add_to_study = _make_geom_backend()
    group = _FakeGeomShape("group")
    add_to_study(group, "inlet")
    st = SmeshState({"salome": b.namespace["salome"], "smesh": object(), "inlet": group})
    st.geo_groups["inlet"] = GeoGroup("box_1", "geom", "face")
    b.__dict__["smesh_state"] = st
    assert smesh_call(b, "rename_object", {"name": "inlet", "new_name": "Entree"})["ok"]
    smesh_forget(b, ["inlet"])
    assert not study.FindObjectByName("Entree", "GEOM")


@pytest.mark.parametrize("entry, expected", [
    ({"component": "GEOM", "kind": "solid"}, ("geom", {})),
    ({"component": "GEOM", "kind": "group", "parent": "Box"}, ("geom", {})),
    ({"component": "SHAPERSTUDY", "kind": "shape"}, ("shaper", {})),
    ({"component": "SHAPER", "kind": "solid", "parent": "Part_1"}, ("shaper", {})),
    ({"component": "SMESH", "kind": "mesh"}, ("smesh", {})),
    ({"component": "SMESH", "kind": "mesh_group", "parent": "M"}, ("smesh", {"mesh": "M"})),
    ({"component": "SMESH", "kind": "submesh", "parent": "M"}, ("smesh", {"mesh": "M"})),
    ({"component": "FIELDS"}, None),
])
def test_rename_call_picks_the_module_of_a_study_object(entry, expected):
    got = rename_call({"name": "Old", **entry}, "New")
    assert got == (expected and (expected[0], {"name": "Old", "new_name": "New", **expected[1]}))


# ---------------------------------------------------------------------------
# 10. SHAPER tools take a renamed session object by its new name
# ---------------------------------------------------------------------------
def _renamed_shaper_backend(monkeypatch):
    feats = {n: _FakeShaperFeat(k, n, [_FakeShaperResult(n)])
             for n, k in (("sa_box_1", "Box"), ("sa_axis_1", "Axis"), ("sa_box_2", "Box"))}
    b, st, _, _ = _make_shaper_backend(monkeypatch, session_objs=[
        ("sa_box_1", "solid", feats["sa_box_1"]), ("sa_axis_1", "axis", feats["sa_axis_1"]),
        ("sa_box_2", "solid", feats["sa_box_2"])])
    assert shaper_rename(b, {"name": "sa_box_1", "new_name": "box_1"})["ok"]
    assert shaper_rename(b, {"name": "sa_axis_1", "new_name": "Hinge"})["ok"]
    return b, st


@pytest.mark.parametrize("tool, args, expected", [
    ("measure", {"names": ["box_1", "sa_box_2"]}, {"names": ["sa_box_1", "sa_box_2"]}),
    ("get_subshapes", {"shape": "box_1", "sub_type": "face"},
     {"shape": "sa_box_1", "sub_type": "face"}),
    ("rotate", {"shape": "box_1", "axis": "Hinge"}, {"shape": "sa_box_1", "axis": "sa_axis_1"}),
    ("create_sketch", {"plane": {"face": "F2", "of": "box_1"}},
     {"plane": {"face": "F2", "of": "sa_box_1"}}),
    ("sketch_add", {"sketch": "s", "entities": [{"type": "projection", "of": "box_1"}]},
     {"sketch": "s", "entities": [{"type": "projection", "of": "sa_box_1"}]}),
    # names of new things and ids inside a sketch are not objects
    ("make_group", {"shape": "box_1", "name": "box_1"}, {"shape": "sa_box_1", "name": "box_1"}),
    ("sketch_copy", {"sketch": "s", "of": ["box_1"], "axis": "Hinge"},
     {"sketch": "s", "of": ["box_1"], "axis": "Hinge"}),
    ("make_sphere", {"center": [0, 0, 0], "r": 2}, {"center": [0, 0, 0], "r": 2}),
])
def test_shaper_tool_arguments_accept_the_new_name(monkeypatch, tool, args, expected):
    b, _ = _renamed_shaper_backend(monkeypatch)
    assert sh_state.with_handles(b, tool, args) == expected


def test_shaper_measure_of_a_renamed_object_is_not_refused_as_foreign(monkeypatch):
    # seen live: "'box_1' belongs to existing SHAPER part 'Part_1', while this session ..."
    b, _ = _renamed_shaper_backend(monkeypatch)
    monkeypatch.setattr("executor.shaper.features.measure", lambda ex, n: {"volume": 1000.0})
    monkeypatch.setattr("executor.shaper.features.results_of", lambda ex, n: [])
    monkeypatch.setattr(sh_state, "_find_part_with_object",
                        lambda n: ("Part_1", object(), object()))
    from executor import shaper
    r = shaper.call_tool(b, "measure", {"names": ["box_1"]})
    assert r["ok"], r
    assert r["measurements"] == {"sa_box_1": {"volume": 1000.0}}


def test_selecting_a_renamed_axis_uses_its_current_name(monkeypatch):
    from executor.shaper.primitives import _axis
    b, _ = _renamed_shaper_backend(monkeypatch)
    assert _axis(b, "sa_axis_1", "axis") == ('model.selection("EDGE", \'Hinge\')', ["sa_axis_1"])


def test_world_axis_is_never_taken_for_an_object_renamed_like_it(monkeypatch):
    b, _ = _renamed_shaper_backend(monkeypatch)
    assert shaper_rename(b, {"name": "sa_axis_1", "new_name": "OX"})["ok"]
    args = {"shape": "sa_box_1", "axis": "OX"}
    assert sh_state.with_handles(b, "rotate", args) == args
