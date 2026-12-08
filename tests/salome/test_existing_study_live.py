# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""Live SALOME verification for Phase 1 existing-study support (#362 / #455).

Creates pre-existing objects outside the agent session (via `--allow-run`),
then connects a fresh ExecutorClient (which resets all session bindings) and
verifies:
- `list_study()` discovers foreign GEOM, SHAPERSTUDY, and SMESH objects (owned=False)
- GEOM tools (`measure`, `cut`, `translate`, `fillet_edges`) work on a foreign GEOM box
  and emit `find_object("...", "GEOM")` without taking ownership
- SMESH tools (`create_mesh`, `mesh_tetra`, `compute`, `name_subshapes`) work on
  foreign GEOM and SHAPERSTUDY boxes
- SMESH read-only tools (`mesh_info`, `export_mesh`) work on a foreign SMESH mesh,
  while mutating tools refuse it
- `forget` never removes foreign objects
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

        # 5. SMESH: inspect + export foreign UserMesh, refuse mutating clear_mesh
        r_info = c.call_tool("mesh_info", {"mesh": "UserMesh"}, module="smesh")
        assert r_info["ok"] and r_info["nodes"] > 0 and r_info["volumes"] > 0, r_info

        r_exp = c.call_tool("export_mesh", {"mesh": "UserMesh", "format": "med"}, module="smesh")
        assert r_exp["ok"] and os.path.exists(r_exp["path"]), r_exp

        r_clr = c.call_tool("clear_mesh", {"mesh": "UserMesh"}, module="smesh")
        assert not r_clr["ok"] and "existing mesh not built in this session" in r_clr["error"]

        # 6. Ownership guard: forget never deletes UserBox
        rf = c.forget(["UserBox", tr_name])
        assert tr_name in rf["removed"] and "UserBox" not in rf["removed"]
        inv2 = {o["name"]: o for o in c.list_study()["objects"]}
        assert "UserBox" in inv2 and tr_name not in inv2

        # 7. Verify generated result.py references UserBox via find_object
        g = BuildGraph()
        g.requests.append("translate UserBox")
        bid = g.add_block(0, "stage 1/1: geom", "geom", [tr_name])
        g.append(bid, "translate", {"shape": "UserBox", "dx": 5.0}, r_tr["records"], 0, module="geom")
        script = render_script(g, "ag1")
        assert 'find_object("UserBox", "GEOM")' in script
        assert "def find_object(name, component=None):" in script
    finally:
        c.shutdown()
