# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from types import SimpleNamespace
from unittest.mock import MagicMock

from salome_agent.build_graph import BuildGraph
from salome_agent.graph import _amend_module, _plan_node, _run_stage_node
from salome_agent.nodes.planner import plan
from salome_agent.study_context import fetch_existing_study, format_study_context


def test_fetch_existing_study_filters_owned_and_handles_missing_client():
    assert fetch_existing_study(None) == []
    client = SimpleNamespace(list_study=lambda: {
        "objects": [
            {"name": "Box_1", "component": "GEOM", "kind": "solid", "visible": True, "owned": False},
            {"name": "sa_r1_box_1", "component": "GEOM", "kind": "solid", "visible": True, "owned": True},
            {"name": "legacy", "type": ""},  # no owned key -> ignored
        ]
    })
    got = fetch_existing_study(client)
    assert [o["name"] for o in got] == ["Box_1"]


def test_format_study_context_orders_visible_first_and_caps_hidden():
    objs = [
        {"name": "old_1", "component": "GEOM", "kind": "solid", "parent": None, "visible": False, "owned": False},
        {"name": "Box_1", "component": "GEOM", "kind": "solid", "parent": None, "visible": True, "owned": False},
        {"name": "top", "component": "GEOM", "kind": "group", "parent": "Box_1", "visible": False, "owned": False},
        {"name": "Mesh_1", "component": "SMESH", "kind": "mesh", "parent": None, "visible": True, "owned": False},
    ]
    text = format_study_context(objs, max_hidden=1)
    assert "Objects already in the study" in text
    assert text.index("Box_1") < text.index("old_1")
    assert "[GEOM, solid, visible]" in text
    assert "[SMESH, mesh, visible]" in text
    assert "1 more hidden" in text


def test_planner_receives_study_context_and_routing_rules():
    llm = MagicMock()
    llm.loop_retries = 0
    llm.chat.return_value = {"stages": [{"module": "geom", "intent": "fillet Box_1", "params": {}}]}
    ctx = format_study_context([
        {"name": "Box_1", "component": "GEOM", "kind": "solid", "parent": None, "visible": True, "owned": False},
    ])
    stages = plan("fillet Box_1 by 2 mm", llm, study_context=ctx)
    assert stages[0]["module"] == "geom"
    sent = llm.chat.call_args.kwargs["messages"]
    assert "GEOM" in sent[0]["content"] and "existing" in sent[0]["content"].lower()
    assert "Box_1" in sent[1]["content"]


def test_amend_module_picks_geom_for_foreign_geom_when_graph_has_no_cad():
    g = BuildGraph()
    existing = [
        {"name": "Box_1", "component": "GEOM", "kind": "solid", "parent": None, "visible": True, "owned": False},
    ]
    assert _amend_module({"user_request": "fillet Box_1"}, g, existing=existing) == "geom"
    assert _amend_module({"user_request": "make a new cube"}, g, existing=[]) == "shaper"


def test_amend_module_picks_geom_when_visible_box_is_geom_and_shaper_is_hidden():
    g = BuildGraph()
    existing = [
        {"name": "Box_1", "component": "GEOM", "kind": "solid", "parent": None, "visible": True, "owned": False},
        {"name": "Box_1_1", "component": "SHAPERSTUDY", "kind": "shape", "parent": None, "visible": False, "owned": False},
    ]
    assert _amend_module(
        {"user_request": "Fillet all edges of the visible box by 2 mm"}, g, existing=existing
    ) == "geom"
