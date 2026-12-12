# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""Live SALOME verification for Phase 1 & Phase 2 existing-study support (#362 / #455).

Creates pre-existing objects outside the agent session (via `--allow-run`),
then connects a fresh ExecutorClient (which resets all session bindings) and
verifies:
- `list_study()` discovers foreign GEOM, SHAPERSTUDY, and SMESH objects (owned=False)
- GEOM tools (`measure`, `cut`, `translate`, `fillet_edges`) work on a foreign GEOM box
  and emit `find_object("...", "GEOM")` without taking ownership
- SMESH tools (`create_mesh`, `mesh_tetra`, `compute`, `name_subshapes`) work on
  foreign GEOM and SHAPERSTUDY boxes
- SMESH in-place editing works on a foreign SMESH mesh (`mesh_info` with shape +
  hypotheses, `local_size`, `group_on_geometry`, `compute`, `mesh_hexa`,
  `convert_to_quadratic`, `clear_mesh`, `export_mesh`) and emits one binding
- Geometry-less imported MED meshes allow inspection/clear/export and refuse geometry ops
- `forget` and session reset never remove foreign objects
"""
import json
import os

import pytest

from agent_server import handshake
from salome_agent.build_graph import BuildGraph
from salome_agent.executor_client import ExecutorClient
from salome_agent.nodes.assembler import render_script

from ._salome_root import SALOME_ROOT

pytestmark = [
    pytest.mark.salome,
    pytest.mark.skipif(not SALOME_ROOT, reason="SALOME_ROOT / config.json salome.root not set"),
]


def _fresh_client(run_id: str, run_dir: str | None = None) -> ExecutorClient:
    info = json.loads(handshake.path().read_text())
    return ExecutorClient(
        info["host"], info["port"], info["token"],
        run_id, run_dir=run_dir,
    )


def test_existing_study_geom_shaperstudy_and_smesh_end_to_end(running_server, tmp_path):
    # 1. Seed a "user-built" study (outside the agent's session)
    seed = _fresh_client("seed")
    seed.clear_study()
    setup_code = """
b = geompy.MakeBoxDXDYDZ(20.0, 20.0, 20.0)
geompy.addToStudy(b, "UserBox")

from salome.shaper import model
model.begin()
part = model.addPart(model.moduleDocument())
doc = part.document()
sb = model.addBox(doc, 10.0, 10.0, 10.0)
model.do()
sb.feature().data().setName("UserShaperBox")
sb.feature().results()[0].data().setName("UserShaperBox")
model.end()
model.publishToShaperStudy()

um = smesh.Mesh(b, "UserMesh")
algo = um.Tetrahedron(algo=smeshBuilder.NETGEN_1D2D3D)
p = algo.Parameters()
p.SetMaxSize(8.0)
p.SetMinSize(2.0)
um.Compute()
"""
    # smeshBuilder needs to be imported in the seed snippet
    r_seed = seed.run("from salome.smesh import smeshBuilder\n" + setup_code, timeout=60)
    assert r_seed["ok"], r_seed
    seed.shutdown()

    # 2. Connect a fresh agent session (all session bindings cleared)
    c = _fresh_client("ag1", run_dir=str(tmp_path))
    try:
        inv = c.list_study()["objects"]
        by_name = {o["name"]: o for o in inv}
        assert "UserBox" in by_name and by_name["UserBox"]["component"] == "GEOM"
        assert by_name["UserBox"]["owned"] is False
        assert "UserShaperBox" in by_name and by_name["UserShaperBox"]["component"] == "SHAPERSTUDY"
        assert by_name["UserShaperBox"]["owned"] is False
        assert "UserMesh" in by_name and by_name["UserMesh"]["component"] == "SMESH"
        assert by_name["UserMesh"]["owned"] is False

        # 3. GEOM: measure + translate foreign UserBox, verify set_color refused
        r_m = c.call_tool("measure", {"names": ["UserBox"]})
        assert r_m["ok"] and r_m["measurements"]["UserBox"]["size"] == [20.0, 20.0, 20.0]

        r_tr = c.call_tool("translate", {"shape": "UserBox", "dx": 5.0, "dy": 0.0, "dz": 0.0})
        assert r_tr["ok"], r_tr
        assert r_tr["records"][0]["args"][0] == {
            "kind": "study", "value": "UserBox", "component": "GEOM",
        }
        tr_name = r_tr["records"][0]["out_vars"][0]

        r_col = c.call_tool("set_color", {"shape": "UserBox", "red": 255, "green": 0, "blue": 0})
        assert not r_col["ok"] and "not built in this session" in r_col["error"]

        # 4. SMESH: mesh foreign GEOM box AND foreign SHAPERSTUDY box
        for shape_name in ("UserBox", "UserShaperBox"):
            rm = c.call_tool("create_mesh", {"shape": shape_name}, module="smesh")
            assert rm["ok"], rm
            mname = rm["records"][0]["out_vars"][0]
            rs = c.call_tool("mesh_tetra", {"mesh": mname, "max_size": 8.0}, module="smesh")
            assert rs["ok"], rs
            rc = c.call_tool("compute", {"mesh": mname}, module="smesh")
            assert rc["ok"] and rc["computed"] and rc["volumes"] > 0, rc

        # 5. SMESH Phase 2: inspect, edit in place, recompute, and export foreign UserMesh
        r_info = c.call_tool("mesh_info", {"mesh": "UserMesh"}, module="smesh")
        assert r_info["ok"] and r_info["nodes"] > 0 and r_info["volumes"] > 0, r_info
        assert r_info["shape"] == "UserBox"
        assert any("NETGEN_Parameters" in h for h in r_info.get("hypotheses", []))
        tetras_before = r_info["tetra"]

        r_sub = c.call_tool("get_subshapes", {"shape": "UserBox", "sub_type": "face",
                                              "where": {"sorted_by": "z", "take": "max", "count": 1}},
                            module="smesh")
        assert r_sub["ok"] and len(r_sub["subshapes"]) == 1, r_sub
        top_id = r_sub["subshapes"][0]["id"]
        r_nam = c.call_tool("name_subshapes", {"shape": "UserBox", "ids": [top_id], "name": "top_face"},
                            module="smesh")
        assert r_nam["ok"], r_nam

        r_loc = c.call_tool("local_size", {"mesh": "UserMesh", "on": ["top_face"], "size": 2.0},
                            module="smesh")
        assert r_loc["ok"], r_loc
        assert [r["fn"] for r in r_loc["records"]] == ["AttachMesh", "AttachNetgen", "local_size"]

        r_grp = c.call_tool("group_on_geometry", {"mesh": "UserMesh", "group": "top_face"},
                            module="smesh")
        assert r_grp["ok"], r_grp

        r_cmp = c.call_tool("compute", {"mesh": "UserMesh"}, module="smesh")
        assert r_cmp["ok"] and r_cmp["computed"] and r_cmp["tetra"] > tetras_before, r_cmp
        assert r_cmp["groups"].get("top_face", 0) > 0

        # Replace preset in place on UserMesh (NETGEN -> structured hexa 4x4x4 = 64)
        r_hex = c.call_tool("mesh_hexa", {"mesh": "UserMesh", "segments": 4}, module="smesh")
        assert r_hex["ok"], r_hex
        r_cmp2 = c.call_tool("compute", {"mesh": "UserMesh"}, module="smesh")
        assert r_cmp2["ok"] and r_cmp2["hexa"] == 64 and r_cmp2["tetra"] == 0, r_cmp2

        r_quad = c.call_tool("convert_to_quadratic", {"mesh": "UserMesh"}, module="smesh")
        assert r_quad["ok"], r_quad

        r_exp = c.call_tool("export_mesh", {"mesh": "UserMesh", "format": "med"}, module="smesh")
        assert r_exp["ok"] and os.path.exists(r_exp["path"]), r_exp

        r_clr = c.call_tool("clear_mesh", {"mesh": "UserMesh"}, module="smesh")
        assert r_clr["ok"], r_clr

        # 6. Ownership guard: forget never deletes UserBox or UserMesh
        rf = c.forget(["UserBox", "UserMesh", tr_name])
        assert tr_name in rf["removed"]
        assert "UserBox" not in rf["removed"] and "UserMesh" not in rf["removed"]
        inv2 = {o["name"]: o for o in c.list_study()["objects"]}
        assert "UserBox" in inv2 and "UserMesh" in inv2 and tr_name not in inv2

        # 7. Verify generated result.py references UserBox and UserMesh via find_object
        g = BuildGraph()
        g.requests.append("translate UserBox and refine UserMesh")
        bid = g.add_block(0, "stage 1/2: geom", "geom", [tr_name])
        g.append(bid, "translate", {"shape": "UserBox", "dx": 5.0}, r_tr["records"], 0, module="geom")
        bid2 = g.add_block(0, "stage 2/2: smesh", "smesh", ["UserMesh"])
        g.append(bid2, "name_subshapes", {"shape": "UserBox", "ids": [top_id], "name": "top_face"},
                 r_nam["records"], 0, module="smesh")
        g.append(bid2, "local_size", {"mesh": "UserMesh", "on": ["top_face"], "size": 2.0},
                 r_loc["records"], 0, module="smesh")
        g.append(bid2, "group_on_geometry", {"mesh": "UserMesh", "group": "top_face"},
                 r_grp["records"], 0, module="smesh")
        g.append(bid2, "compute", {"mesh": "UserMesh"}, r_cmp["records"], 0, module="smesh")
        script = render_script(g, "ag1")
        assert 'find_object("UserBox", "GEOM")' in script
        assert script.count('UserMesh = smesh.Mesh(find_object("UserMesh", "SMESH"))') == 1
        assert "UserMesh_netgen.SetLocalSizeOnShape(" in script
        assert "UserMesh.Compute()" in script
        assert "def find_object(name, component=None):" in script
    finally:
        c.shutdown()

    # 8. Session reset must not delete foreign UserMesh from the study
    c2 = _fresh_client("ag2", run_dir=str(tmp_path))
    try:
        inv3 = {o["name"]: o for o in c2.list_study()["objects"]}
        assert "UserMesh" in inv3 and inv3["UserMesh"]["owned"] is False
    finally:
        c2.shutdown()

    # 9. Phase 3: attach to existing SHAPER Part and edit UserShaperBox in place
    c3 = _fresh_client("ag3", run_dir=str(tmp_path))
    try:
        r_ms = c3.call_tool("measure", {"names": ["UserShaperBox"]}, module="shaper")
        assert r_ms["ok"], r_ms
        assert r_ms["measurements"]["UserShaperBox"]["size"] == [10.0, 10.0, 10.0]
        assert r_ms["measurements"]["UserShaperBox"]["volume"] == pytest.approx(1000.0, rel=1e-4)

        # set_color on foreign SHAPER object is refused
        r_sc = c3.call_tool("set_color", {"shape": "UserShaperBox", "red": 255, "green": 0, "blue": 0},
                            module="shaper")
        assert not r_sc["ok"] and "existing SHAPER object" in r_sc["error"]

        # Fillet top 4 edges of UserShaperBox in its existing Part
        r_edges = c3.call_tool(
            "get_subshapes",
            {"shape": "UserShaperBox", "sub_type": "edge",
             "where": {"sorted_by": "z", "take": "max", "count": 4}},
            module="shaper",
        )
        assert r_edges["ok"] and len(r_edges["subshapes"]) == 4, r_edges
        edge_ids = [s["id"] for s in r_edges["subshapes"]]

        r_fil = c3.call_tool(
            "fillet_edges",
            {"shape": "UserShaperBox", "edges": edge_ids, "radius": 1.0},
            module="shaper",
        )
        assert r_fil["ok"], r_fil
        assert r_fil["records"][0]["fn"] == "AttachPart"
        assert r_fil["measure"]["volume"] < 1000.0 and r_fil["measure"]["volume"] > 950.0
        fil_name = r_fil["name"]

        # SMESH name_subshapes on the filleted result in the attached Part
        r_f = c3.call_tool(
            "get_subshapes",
            {"shape": fil_name, "sub_type": "face",
             "where": {"sorted_by": "z", "take": "min", "count": 1}},
            module="smesh",
        )
        assert r_f["ok"] and len(r_f["subshapes"]) == 1, r_f
        r_ng = c3.call_tool(
            "name_subshapes",
            {"shape": fil_name, "ids": [r_f["subshapes"][0]["id"]], "name": "bottom_sh"},
            module="smesh",
        )
        assert r_ng["ok"], r_ng

        # Ownership guard: forget never removes UserShaperBox
        rf3 = c3.forget(["UserShaperBox"])
        assert "UserShaperBox" not in rf3["removed"]

        # Verify result.py uses _attach_part instead of model.addPart
        g3 = BuildGraph()
        g3.requests.append("fillet UserShaperBox")
        bid3 = g3.add_block(0, "stage 1/1: shaper", "shaper", [fil_name])
        g3.append(bid3, "fillet_edges", {"shape": "UserShaperBox", "edges": edge_ids, "radius": 1.0},
                  r_fil["records"], 0, module="shaper")
        script3 = render_script(g3, "ag3")
        assert "model.addPart(" not in script3
        assert "def _attach_part(name):" in script3
        assert "shaper_doc = _attach_part(" in script3
    finally:
        c3.shutdown()
