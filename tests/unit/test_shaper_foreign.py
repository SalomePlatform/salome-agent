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

    # Binding emitted once
    recs1 = sh_state.attach_part_records(st)
    assert len(recs1) == 1 and recs1[0]["fn"] == "AttachPart"
    assert recs1[0]["code"] == "shaper_doc = _attach_part('Part_1')"
    assert sh_state.attach_part_records(st) == []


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
