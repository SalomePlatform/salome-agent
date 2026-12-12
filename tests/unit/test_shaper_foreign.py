# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from types import SimpleNamespace

import pytest

from agent_server.backend import HeadlessBackend, _owned_names
from executor.shaper import state as sh_state
from executor.shaper.queries import tool_set_color
from salome_agent.build_graph import BuildGraph
from salome_agent.nodes.assembler import render_script


def _fake_shape(kind="SOLID"):
    return SimpleNamespace(shapeTypeStr=lambda: kind)


def _fake_res(name, kind="SOLID", concealed=False):
    return SimpleNamespace(
        data=lambda: SimpleNamespace(name=lambda: name),
        shape=lambda: _fake_shape(kind),
        isConcealed=lambda: concealed,
        setDisplayed=lambda v: None,
    )


def _fake_feat(kind, feat_name, results):
    return SimpleNamespace(
        getKind=lambda: kind,
        data=lambda: SimpleNamespace(name=lambda: feat_name),
        results=lambda: list(results),
        firstResult=lambda: results[0] if results else None,
        error=lambda: "",
    )


def _backend_with_shaper_state(pdoc, part_name="Part_1", part_feat=None):
    b = HeadlessBackend(build_namespace=lambda live: {})
    b.begin_session("r1")
    created_part = _fake_feat("Part", "Part_2", [])
    st = sh_state.ShaperState({"shaper_doc": object()}, created_part=created_part)
    b.__dict__["shaper_state"] = st
    return b, st, created_part


def test_ensure_object_attaches_existing_part_and_indexes_foreign_results(monkeypatch):
    r_box = _fake_res("Box_1_1", "SOLID")
    f_box = _fake_feat("Box", "Box_1", [r_box])
    pdoc = SimpleNamespace(allFeatures=lambda: [f_box])
    part_feat = _fake_feat("Part", "Part_1", [])
    b, st, created_part = _backend_with_shaper_state(pdoc, "Part_1", part_feat)

    removed = []
    fake_mod_doc = SimpleNamespace(removeFeature=lambda f: removed.append(f))
    monkeypatch.setattr(sh_state, "_find_part_with_object", lambda n: ("Part_1", pdoc, part_feat) if n == "Box_1_1" else None)
    monkeypatch.setattr(sh_state, "model", lambda: SimpleNamespace(
        begin=lambda: None, end=lambda: None, moduleDocument=lambda: fake_mod_doc,
    ))

    assert sh_state.ensure_object(b, "Box_1_1") is True
    assert st.attached_part == "Part_1"
    assert st.ns["shaper_doc"] is pdoc
    assert "Box_1_1" in st.objects and st.objects["Box_1_1"] == "solid"
    assert "Box_1_1" in st.foreign
    assert removed == [created_part]
    assert "Box_1_1" not in _owned_names(b)

    # Binding emitted on every call so edit_arg / delete_node cannot drop it;
    # codegen deduplicates it across the script.
    recs1 = sh_state.attach_part_records(st)
    assert len(recs1) == 1 and recs1[0]["fn"] == "AttachPart"
    assert recs1[0]["code"] == "shaper_doc = _attach_part('Part_1')"
    assert recs1[0]["out_vars"] == []
    assert sh_state.attach_part_records(st) == recs1


def test_attach_part_survives_delete_node_and_deduplicates_across_blocks():
    from salome_agent.build_graph import BuildGraph
    from salome_agent.nodes.assembler import render_script

    attach = {"fn": "AttachPart", "emit": "stmt",
              "code": "shaper_doc = _attach_part('Part_1')",
              "out_vars": [], "args": [], "publish": None, "keep": True}
    f1 = {"fn": "addFillet", "emit": "stmt",
          "code": "fillet_1 = model.addFillet(shaper_doc, ...)",
          "out_vars": ["fillet_1"], "args": [], "publish": ["fillet_1"]}
    f2 = {"fn": "addChamfer", "emit": "stmt",
          "code": "chamfer_1 = model.addChamfer(shaper_doc, ...)",
          "out_vars": ["chamfer_1"], "args": [], "publish": ["chamfer_1"]}

    g = BuildGraph()
    g.requests.extend(["fillet", "chamfer"])
    b1 = g.add_block(0, "stage 1/1: shaper", "shaper", ["fillet_1"])
    n1 = g.append(b1, "fillet_edges", {}, [attach, f1], 0, module="shaper")
    b2 = g.add_block(1, "turn 2: amend (SHAPER)", "shaper", ["chamfer_1"])
    g.append(b2, "chamfer_edges", {}, [attach, f2], 1, module="shaper")

    script_both = render_script(g, "r1")
    assert script_both.count("shaper_doc = _attach_part('Part_1')") == 1

    g.delete(n1)
    script_after = render_script(g, "r1")
    assert script_after.count("shaper_doc = _attach_part('Part_1')") == 1
    assert "chamfer_1 = model.addChamfer" in script_after


def test_ensure_object_reattaches_when_cached_foreign_feature_is_stale(monkeypatch):
    valid_flag = [True]
    r_old = _fake_res("Box_1_1", "SOLID")
    f_old = SimpleNamespace(
        getKind=lambda: "Box",
        results=lambda: [r_old],
        data=lambda: SimpleNamespace(name=lambda: "Box_1", isValid=lambda: valid_flag[0]),
    )
    pdoc_old = SimpleNamespace(allFeatures=lambda: [f_old])
    pf_old = _fake_feat("Part", "Part_1", [])

    r_new = _fake_res("Box_1_1", "SOLID")
    f_new = SimpleNamespace(
        getKind=lambda: "Box",
        results=lambda: [r_new],
        data=lambda: SimpleNamespace(name=lambda: "Box_1", isValid=lambda: True),
    )
    pdoc_new = SimpleNamespace(allFeatures=lambda: [f_new])
    pf_new = _fake_feat("Part", "Part_1", [])

    b, st, _ = _backend_with_shaper_state(pdoc_old, "Part_1", pf_old)
    current = [("Part_1", pdoc_old, pf_old)]
    monkeypatch.setattr(sh_state, "_find_part_with_object", lambda n: current[0] if n == "Box_1_1" else None)
    monkeypatch.setattr(sh_state, "model", lambda: SimpleNamespace(
        begin=lambda: None, end=lambda: None,
        moduleDocument=lambda: SimpleNamespace(removeFeature=lambda f: None),
    ))

    assert sh_state.ensure_object(b, "Box_1_1") is True
    assert st.ns["shaper_doc"] is pdoc_old

    # Simulate File -> New study: old feature becomes invalid, new Part_1 exists.
    valid_flag[0] = False
    current[0] = ("Part_1", pdoc_new, pf_new)

    assert sh_state.ensure_object(b, "Box_1_1") is True
    assert st.ns["shaper_doc"] is pdoc_new
    assert st.ns["Box_1_1"]._feat is f_new


def test_ensure_object_refuses_foreign_part_after_building_in_new_part(monkeypatch):
    r_box = _fake_res("Box_1_1", "SOLID")
    f_box = _fake_feat("Box", "Box_1", [r_box])
    pdoc = SimpleNamespace(allFeatures=lambda: [f_box])
    part_feat = _fake_feat("Part", "Part_1", [])
    b, st, _ = _backend_with_shaper_state(pdoc, "Part_1", part_feat)
    st.objects["sa_r1_cyl_1"] = "solid"

    monkeypatch.setattr(sh_state, "_find_part_with_object", lambda n: ("Part_1", pdoc, part_feat))
    with pytest.raises(ValueError, match="belongs to existing SHAPER part 'Part_1'"):
        sh_state.ensure_object(b, "Box_1_1")


def test_forget_show_and_set_color_protect_foreign_shaper_objects(monkeypatch):
    r_box = _fake_res("Box_1_1", "SOLID")
    f_box = _fake_feat("Box", "Box_1", [r_box])
    removed_from_doc = []
    pdoc = SimpleNamespace(allFeatures=lambda: [f_box], removeFeature=lambda f: removed_from_doc.append(f))
    b, st, _ = _backend_with_shaper_state(pdoc)
    st.ns["shaper_doc"] = pdoc
    st.objects["Box_1_1"] = "solid"
    st.ns["Box_1_1"] = sh_state._ForeignFeature(f_box, r_box)
    st.foreign.add("Box_1_1")

    monkeypatch.setattr(sh_state, "model", lambda: SimpleNamespace(begin=lambda: None, end=lambda: None))
    assert sh_state.forget(b, ["Box_1_1"]) == []
    assert removed_from_doc == []
    assert sh_state.show(b, ["Box_1_1"], False) == []

    with pytest.raises(ValueError, match="existing SHAPER object not built in this session"):
        tool_set_color(b, {"shape": "Box_1_1", "red": 255, "green": 0, "blue": 0})


def test_assembler_replaces_addpart_with_attach_part_helper():
    g = BuildGraph()
    g.requests.append("fillet Box_1_1")
    bid = g.add_block(0, "stage 1/1: shaper", "shaper", ["sa_r1_fillet_1"])
    rec_attach = {**sh_state.record("AttachPart", "shaper_doc = _attach_part('Part_1')", out=["shaper_doc"]), "keep": True}
    rec_fil = sh_state.record(
        "addFillet",
        'model.do()\nsa_r1_fillet_1 = model.addFillet(shaper_doc, [model.selection("EDGE", "Box_1_1/e1")], 2.0)',
        out=["sa_r1_fillet_1"], refs=["Box_1_1"], publish=True,
    )
    g.append(bid, "fillet_edges", {"shape": "Box_1_1", "edges": "all", "radius": 2.0},
             [rec_attach, rec_fil], 0, module="shaper")

    script = render_script(g, "r1")
    assert "model.addPart(" not in script
    assert "def _attach_part(name):" in script
    assert "shaper_doc = _attach_part('Part_1')" in script
    assert "# note: references pre-existing objects in the open study" in script


def test_evict_stale_clears_geom_smesh_and_shaper_after_new_study():
    from agent_server.backend import evict_stale
    from executor.smesh.state import GeoGroup, MeshInfo, SmeshState

    b = HeadlessBackend(build_namespace=lambda live: {})
    b.geom_bindings["sa_r1_box_1"] = SimpleNamespace(_non_existent=lambda: True)
    b.geom_bindings["live_box"] = SimpleNamespace(_non_existent=lambda: False)

    closed_doc = SimpleNamespace(isOpened=lambda: False)
    b.shaper_state = sh_state.ShaperState({"shaper_doc": closed_doc})
    b.shaper_state.objects["sa_r1_fillet_1"] = "solid"

    dead_mesh = SimpleNamespace(_non_existent=lambda: True)
    live_mesh = SimpleNamespace(_non_existent=lambda: False)
    dead_grp = SimpleNamespace(_non_existent=lambda: True)
    sm = SmeshState({"sa_r1_mesh_1": dead_mesh, "live_mesh": live_mesh, "top": dead_grp})
    sm.meshes["sa_r1_mesh_1"] = MeshInfo("sa_r1_box_1", "geom", var="sa_r1_mesh_1")
    sm.meshes["live_mesh"] = MeshInfo("live_box", "geom", var="live_mesh")
    sm.geo_groups["top"] = GeoGroup("sa_r1_box_1", "geom", "face")
    b.smesh_state = sm

    evict_stale(b)

    assert "sa_r1_box_1" not in b.geom_bindings
    assert "live_box" in b.geom_bindings
    assert "shaper_state" not in b.__dict__
    assert "sa_r1_mesh_1" not in sm.meshes and "sa_r1_mesh_1" not in sm.ns
    assert "live_mesh" in sm.meshes
    assert "top" not in sm.geo_groups and "top" not in sm.ns


def test_shaper_session_inventory_discovers_unpublished_shaper_parts(monkeypatch):
    import sys
    from agent_server.backend import _shaper_session_inventory

    live_res = SimpleNamespace(
        shape=lambda: SimpleNamespace(shapeTypeStr=lambda: "SOLID"),
        data=lambda: SimpleNamespace(name=lambda: "Box_1_1"),
        isConcealed=lambda: False,
        isDisplayed=lambda: True,
    )
    concealed_res = SimpleNamespace(
        shape=lambda: SimpleNamespace(shapeTypeStr=lambda: "SOLID"),
        data=lambda: SimpleNamespace(name=lambda: "Old_Box"),
        isConcealed=lambda: True,
        isDisplayed=lambda: False,
    )
    dup_res = SimpleNamespace(
        shape=lambda: SimpleNamespace(shapeTypeStr=lambda: "SOLID"),
        data=lambda: SimpleNamespace(name=lambda: "Already_Published"),
        isConcealed=lambda: False,
        isDisplayed=lambda: True,
    )
    f_box = SimpleNamespace(getKind=lambda: "Box", results=lambda: [live_res, concealed_res, dup_res])
    pdoc = SimpleNamespace(allFeatures=lambda: [f_box])
    rp = SimpleNamespace(isActivated=lambda: True, partDoc=lambda: pdoc, data=lambda: SimpleNamespace(name=lambda: "Part_1"))
    part_feat = SimpleNamespace(getKind=lambda: "Part", firstResult=lambda: rp)
    sess = SimpleNamespace(hasModuleDocument=lambda: True, moduleDocument=lambda: SimpleNamespace(allFeatures=lambda: [part_feat]))
    fake_api = SimpleNamespace(
        ModelAPI_Session=SimpleNamespace(get=lambda: sess),
        modelAPI_ResultPart=lambda r: r,
    )
    monkeypatch.setitem(sys.modules, "ModelAPI", fake_api)

    items = _shaper_session_inventory(set(), "", {"Already_Published"})
    assert items == [{
        "name": "Box_1_1",
        "component": "SHAPER",
        "entry": "",
        "kind": "solid",
        "parent": "Part_1",
        "visible": True,
        "owned": False,
    }]
