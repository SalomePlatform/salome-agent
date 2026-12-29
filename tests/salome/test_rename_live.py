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
from salome_agent.replay import apply_edit, sync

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


_SEED = """
for name, size in (("M", 10.0), ("Y", 40.0)):
    geompy.addToStudy(geompy.MakeBoxDXDYDZ(size, size, size), name)
b = geompy.MakeBoxDXDYDZ(20.0, 20.0, 20.0)
geompy.addToStudy(b, "Base")
f = geompy.SubShapeAllSorted(b, geompy.ShapeType["FACE"])[0]
geompy.addToStudyInFather(b, f, "F")
for name, n in (("MeshM", 2), ("MeshY", 4)):
    m = smesh.Mesh(b, name)
    m.Segment().NumberOfSegments(n)
    m.Quadrangle()
    m.Segment(geom=f).NumberOfSegments(2 * n)
    m.GetSubMesh(f, "Local")
    m.Compute()
"""


def _step(c, g, bid, module, tool, args):
    r = c.call_tool(tool, args, module=module)
    assert r["ok"], r
    return g.append(bid, tool, args, r["records"], 0, module=module)


def test_edit_before_reused_names_and_undo_live(running_server, tmp_path):
    """M -> N then Y -> M: an edit of a step on the first M must not use Y."""
    seed = _fresh_client("seed_reuse")
    seed.clear_study()
    r = seed.run(_SEED, timeout=60)
    assert r["ok"], r
    seed.close()

    c = _fresh_client("reuse_live", run_dir=str(tmp_path))
    try:
        g = BuildGraph()
        g.requests = ["work on M"]
        bg = g.add_block(0, "stage 1/2: geom", "geom", [])
        bm = g.add_block(0, "stage 2/2: smesh", "smesh", [])
        n_tr = _step(c, g, bg, "geom", "translate", {"shape": "M", "dx": 5.0, "dy": 0.0, "dz": 0.0})
        n_exp = _step(c, g, bm, "smesh", "export_mesh", {"mesh": "MeshM", "format": "med"})
        before = g.copy()
        for old, new in (("M", "N"), ("Y", "M")):
            _step(c, g, bg, "geom", "rename_object", {"name": old, "new_name": new})
            _step(c, g, bm, "smesh", "rename_object", {"name": f"Mesh{old}", "new_name": f"Mesh{new}"})
        _step(c, g, bm, "smesh", "rename_object",
              {"name": "Local", "new_name": "Fine", "mesh": "MeshN"})

        def names():
            return sorted(o["name"] for o in c.list_study()["objects"] if not o["owned"])

        def width(name):
            r = c.call_tool("measure", {"names": [name]})
            assert r["ok"] and r["measurements"].get(name), r
            x0, x1 = r["measurements"][name]["bbox"][:2]
            return x1 - x0

        renamed = names()
        assert {"N", "M", "MeshN", "MeshM", "Fine", "Local"} <= set(renamed)
        assert not {"Y", "MeshY"} & set(renamed)

        edited, _ = apply_edit(c, g, n_tr, "dx", 7.0)
        moved = edited.nodes[n_tr].out_vars[0]
        assert width(moved) == pytest.approx(10.0, abs=1e-3)
        assert width("N") == pytest.approx(10.0, abs=1e-3) and width("M") == pytest.approx(40.0, abs=1e-3)
        assert names() == renamed

        edited, _ = apply_edit(c, edited, n_exp, "format", "unv")
        assert names() == renamed
        expected = tmp_path / "expected.unv"
        r = c.run(f'smesh.Mesh(find_object("MeshN", "SMESH")).ExportUNV({str(expected)!r})', timeout=60)
        assert r["ok"], r
        assert (tmp_path / "MeshM.unv").stat().st_size == expected.stat().st_size

        back = sync(c, current=edited, target=before)
        assert width(back.nodes[n_tr].out_vars[0]) == pytest.approx(10.0, abs=1e-3)
        assert {"M", "Y", "MeshM", "MeshY"} <= set(names())
        assert names().count("Local") == 2 and "Fine" not in names()

        # result.py, run in order on the study as it was, gives the same names
        script = render_script(edited, "reuse_live")
        c.forget(back.all_out_vars())
        # its export goes to the folder it runs from
        r = c.run(f"import os\n_cwd = os.getcwd()\nos.chdir({str(tmp_path)!r})", timeout=60)
        assert r["ok"], r
        try:
            r = c.run(script, timeout=60)
        finally:
            c.run("os.chdir(_cwd)", timeout=60)
        assert r["ok"], r
        assert {"N", "M", "MeshN", "MeshM", "Fine", "Local"} <= set(names())
        assert not {"Y", "MeshY"} & set(names())
    finally:
        c.close()


def test_rename_of_a_built_shaper_solid_is_kept_by_an_edit_live(running_server):
    c = _fresh_client("shaper_live")
    c.clear_study()
    try:
        assert c.run('geompy.addToStudy(geompy.MakeBoxDXDYDZ(1, 1, 1), "Body")', timeout=60)["ok"]
        g = BuildGraph()
        g.requests = ["a box"]
        bid = g.add_block(0, "stage 1/1: shaper", "shaper", [])
        n_box = _step(c, g, bid, "shaper", "make_box",
                      {"center": [0, 0, 0], "dx": 5.0, "dy": 5.0, "dz": 5.0})
        box = g.nodes[n_box].out_vars[0]
        _step(c, g, bid, "shaper", "rename_object", {"name": box, "new_name": "Body"})
        apply_edit(c, g, n_box, "dx", 8.0)
        m = c.call_tool("measure", {"names": [box]}, module="shaper")["measurements"][box]
        assert m["volume"] == pytest.approx(200.0)
        comps = sorted(o["component"] for o in c.list_study()["objects"] if o["name"] == "Body")
        assert comps == ["GEOM", "SHAPERSTUDY"]     # the user's GEOM box is still there
    finally:
        c.close()


def test_tools_take_renamed_shaper_objects_by_their_new_name_live(running_server, tmp_path):
    c = _fresh_client("newname_live", run_dir=str(tmp_path))
    try:
        g = BuildGraph()
        g.requests = ["work on renamed objects"]
        bs = g.add_block(0, "stage 1/2: shaper", "shaper", [])
        bm = g.add_block(0, "stage 2/2: smesh", "smesh", [])

        def make(tool, args, new):
            nid = _step(c, g, bs, "shaper", tool, args)
            var = g.nodes[nid].out_vars[-1]     # after its helper points
            _step(c, g, bs, "shaper", "rename_object", {"name": var, "new_name": new})
            return nid, var

        n_box, box = make("make_box", {"center": [0, 0, 0], "dx": 100, "dy": 50, "dz": 20}, "Plate")
        make("make_axis", {"point": [0, 0, 0], "direction": [0, 0, 1]}, "Hinge")
        make("make_point", {"x": 200, "y": 0, "z": 0}, "Pin")
        make("make_plane", {"point": [0, 0, 0], "normal": [1, 0, 0]}, "Middle")

        r = c.call_tool("measure", {"names": ["Plate"]}, module="shaper")
        assert r["ok"] and r["measurements"][box]["volume"] == pytest.approx(1e5), r
        for module in ("shaper", "smesh"):
            r = c.call_tool("get_subshapes", {
                "shape": "Plate", "sub_type": "face",
                "where": {"on_plane": {"point": [0, 0, 10], "normal": [0, 0, 1]}, "state": "on"}},
                module=module)
            assert r["ok"], r
        r = c.call_tool("get_subshapes", {"shape": "Plate", "sub_type": "face"}, module="smesh")
        top = max(r["subshapes"], key=lambda s: s["centre"][2])["id"]
        _step(c, g, bm, "smesh", "name_subshapes", {"shape": "Plate", "ids": [top], "name": "top"})

        _step(c, g, bs, "shaper", "make_sphere", {"center": "Pin", "radius": 5})
        n_cut = _step(c, g, bs, "shaper", "partition",
                      {"shapes": ["Plate"], "tools": ["Middle"]})
        n_rot = _step(c, g, bs, "shaper", "rotate",
                      {"shape": g.nodes[n_cut].out_vars[-1], "axis": "Hinge", "angle_deg": 90})
        turned = g.nodes[n_rot].out_vars[-1]
        r = c.call_tool("measure", {"names": [turned]}, module="shaper")
        assert r["measurements"][turned]["size"] == pytest.approx([50, 100, 20], abs=1e-3)

        # an edit of the first step rebuilds the ones that used the new names
        edited, _ = apply_edit(c, g, n_box, "dx", 150)
        turned = edited.nodes[n_rot].out_vars[-1]
        r = c.call_tool("measure", {"names": [turned]}, module="shaper")
        assert r["measurements"][turned]["size"] == pytest.approx([50, 150, 20], abs=1e-3)
        r = c.call_tool("measure", {"names": ["Plate"]}, module="shaper")
        assert r["ok"] and r["measurements"][box], r
    finally:
        c.close()
