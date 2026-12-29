# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""Live SALOME verification for object renaming across GEOM, SHAPER, and SMESH
(session-built objects AND pre-existing study objects on feat/362)."""
import json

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


def test_rename_session_and_preexisting_geom_shaper_smesh_live(running_server, tmp_path):
    # 1. Seed pre-existing GEOM, SHAPER, and SMESH objects outside the agent session
    seed = _fresh_client("seed_rename")
    seed.clear_study()
    setup_code = """
from salome.smesh import smeshBuilder
b = geompy.MakeBoxDXDYDZ(20.0, 20.0, 20.0)
geompy.addToStudy(b, "LegacyBox")

from salome.shaper import model
model.begin()
part = model.addPart(model.moduleDocument())
doc = part.document()
sb = model.addBox(doc, 10.0, 10.0, 10.0)
model.do()
sb.feature().data().setName("LegacyShaper")
sb.feature().results()[0].data().setName("LegacyShaper")
model.end()
model.publishToShaperStudy()

um = smesh.Mesh(b, "LegacyMesh")
algo = um.Tetrahedron(algo=smeshBuilder.NETGEN_1D2D3D)
um.Compute()
"""
    r_seed = seed.run(setup_code, timeout=60)
    assert r_seed["ok"], r_seed
    seed.shutdown()

    # 2. Fresh agent session: rename pre-existing GEOM, SHAPER, SMESH objects + a new session box
    c = _fresh_client("rename_live", run_dir=str(tmp_path))
    try:
        r_fg = c.call_tool("rename_object", {"name": "LegacyBox", "new_name": "BoiteAncienne"}, module="geom")
        assert r_fg["ok"] and r_fg["foreign"] is True

        r_fs = c.call_tool("rename_object", {"name": "LegacyShaper", "new_name": "CorpsAncien"}, module="shaper")
        assert r_fs["ok"] and r_fs["foreign"] is True

        r_fm = c.call_tool("rename_object", {"name": "LegacyMesh", "new_name": "MaillageAncien"}, module="smesh")
        assert r_fm["ok"] and r_fm["foreign"] is True

        r_new = c.call_tool("make_box", {"dx": 5.0, "dy": 5.0, "dz": 5.0}, module="geom")
        assert r_new["ok"]
        var = r_new["records"][0]["out_vars"][0]
        r_rn = c.call_tool("rename_object", {"name": var, "new_name": "CubeNeuf"}, module="geom")
        assert r_rn["ok"] and r_rn["foreign"] is False

        inv = {o["name"]: o for o in c.list_study()["objects"]}
        assert inv["BoiteAncienne"]["owned"] is False
        assert inv["CorpsAncien"]["owned"] is False
        assert inv["MaillageAncien"]["owned"] is False
        assert inv["CubeNeuf"]["owned"] is True

        # Ownership invariant: forget() must NEVER delete renamed foreign objects
        r_del = c.forget(["BoiteAncienne", "CorpsAncien", "MaillageAncien", "CubeNeuf"])
        assert r_del["ok"]
        inv_after = {o["name"]: o for o in c.list_study()["objects"]}
        assert "BoiteAncienne" in inv_after
        assert "CorpsAncien" in inv_after
        assert "MaillageAncien" in inv_after
        assert "CubeNeuf" not in inv_after

        # Standalone result.py compiles cleanly
        g = BuildGraph()
        g.requests = ["rename study objects"]
        bg = g.add_block(0, "stage 1/3: geom", "geom", [var])
        g.append(bg, "rename_object", {"name": "LegacyBox", "new_name": "BoiteAncienne"},
                 r_fg["records"], 0, module="geom")
        g.append(bg, "make_box", {"dx": 5.0, "dy": 5.0, "dz": 5.0}, r_new["records"], 0, module="geom")
        g.append(bg, "rename_object", {"name": var, "new_name": "CubeNeuf"},
                 r_rn["records"], 0, module="geom")
        bs = g.add_block(0, "stage 2/3: shaper", "shaper", [])
        g.append(bs, "rename_object", {"name": "LegacyShaper", "new_name": "CorpsAncien"},
                 r_fs["records"], 0, module="shaper")
        bm = g.add_block(0, "stage 3/3: smesh", "smesh", [])
        g.append(bm, "rename_object", {"name": "LegacyMesh", "new_name": "MaillageAncien"},
                 r_fm["records"], 0, module="smesh")
        script = render_script(g, "rename_live")
        compile(script, "result.py", "exec")
    finally:
        c.close()
