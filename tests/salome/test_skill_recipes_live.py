# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""The built-in skills' procedures, step by step with the real tools: a skill
whose steps no longer work fails here, not in a user's run."""
import math

import pytest

from ._salome_root import SALOME_ROOT

pytestmark = [pytest.mark.salome,
              pytest.mark.skipif(SALOME_ROOT is None,
                                 reason="set SALOME_ROOT or salome.root in config.json")]

R, A, H = 50.0, 20.0, 100.0


def _ok(client, module, tool, **args):
    r = client.call_tool(tool, args, module=module)
    assert r["ok"] is True, r.get("error")
    return r


def _o_grid_sketch(c):
    d = R / math.sqrt(2)
    sk = _ok(c, "shaper", "create_sketch", plane="XOY")["result_shape"]
    _ok(c, "shaper", "sketch_add", sketch=sk, entities=[
        {"id": "A1", "type": "arc", "center": [0, 0], "start": [d, -d], "end": [d, d]},
        {"id": "A2", "type": "arc", "center": [0, 0], "start": [d, d], "end": [-d, d]},
        {"id": "A3", "type": "arc", "center": [0, 0], "start": [-d, d], "end": [-d, -d]},
        {"id": "A4", "type": "arc", "center": [0, 0], "start": [-d, -d], "end": [d, -d]},
        {"id": "S", "type": "polyline", "points": [[-A, -A], [A, -A], [A, A], [-A, A]],
         "closed": True},
        {"id": "D1", "type": "line", "start": [A, A], "end": [d, d]},
        {"id": "D2", "type": "line", "start": [-A, A], "end": [-d, d]},
        {"id": "D3", "type": "line", "start": [-A, -A], "end": [-d, -d]},
        {"id": "D4", "type": "line", "start": [A, -A], "end": [d, -d]},
    ])
    regions = _ok(c, "shaper", "close_sketch", sketch=sk)["regions"]
    assert len(regions) == 5
    return sk, regions


def test_o_grid_3d_hexa(agent_client):
    c = agent_client
    sk, _ = _o_grid_sketch(c)
    ext = _ok(c, "shaper", "extrude", base=sk, size=H)["result_shape"]
    info = _ok(c, "smesh", "shape_info", names=[ext])["shapes"][ext]
    assert info["type"] == "compsolid" and info["faces"] == 22
    m = _ok(c, "smesh", "create_mesh", shape=ext)["name"]
    _ok(c, "smesh", "mesh_hexa", mesh=m, segments=8)
    r = _ok(c, "smesh", "compute", mesh=m)
    assert r["computed"] and not r["errors"]
    assert r["hexa"] == 5 * 8 ** 3 and r["tetra"] == r["prism"] == 0
    assert r["volume"] > 0.99 * r["shape_volume"]


def test_o_grid_3d_radial_refinement(agent_client):
    c = agent_client
    sk, _ = _o_grid_sketch(c)
    ext = _ok(c, "shaper", "extrude", base=sk, size=H)["result_shape"]
    m = _ok(c, "smesh", "create_mesh", shape=ext)["name"]
    _ok(c, "smesh", "mesh_hexa", mesh=m, segments=8)
    edges = _ok(c, "smesh", "get_subshapes", shape=ext, sub_type="edge",
                where="all")["subshapes"]
    radial = [e["id"] for e in edges
              if e["size"] and abs(e["size"] - (R - A * math.sqrt(2))) < 1e-3]
    assert len(radial) == 8
    _ok(c, "smesh", "name_subshapes", shape=ext, ids=radial, name="radial")
    _ok(c, "smesh", "edge_segments", mesh=m, on=["radial"], count=10, ratio=3)
    r = _ok(c, "smesh", "compute", mesh=m)
    assert r["computed"] and not r["errors"]
    assert r["hexa"] == 8 ** 3 + 4 * 8 * 8 * 10


def test_o_grid_2d_quadrangles(agent_client):
    c = agent_client
    sk, regions = _o_grid_sketch(c)
    faces = [_ok(c, "shaper", "make_face", sketch=sk, regions=[g["index"]])["result_shape"]
             for g in regions]
    part = _ok(c, "shaper", "partition", shapes=faces)["result_shape"]
    m = _ok(c, "smesh", "create_mesh", shape=part)["name"]
    _ok(c, "smesh", "set_algorithm", mesh=m, dimension=1, algorithm="segment")
    _ok(c, "smesh", "set_hypothesis", mesh=m, kind="number_of_segments", params={"count": 8})
    _ok(c, "smesh", "set_algorithm", mesh=m, dimension=2, algorithm="quadrangle")
    _ok(c, "smesh", "set_hypothesis", mesh=m, kind="quadrangle_parameters",
        params={"type": "quadrangle_preference"})
    r = _ok(c, "smesh", "compute", mesh=m)
    assert r["computed"] and not r["errors"]
    assert r["quadrangles"] == 5 * 8 ** 2 and r["triangles"] == 0


def test_hole_to_node(agent_client):
    c = agent_client
    face = _ok(c, "geom", "make_profile_face", start=[0, 0, 0], segments=[
        {"to": [100, 0, 0]}, {"to": [100, 50, 0]}, {"to": [0, 50, 0]},
        {"to": [0, 0, 0]}])["result_shape"]
    pts = [_ok(c, "geom", "make_point", x=x, y=25, z=0)["result_shape"] for x in (30, 70)]
    part = _ok(c, "geom", "partition", shapes=[face], tools=pts)["result_shape"]
    vertices = _ok(c, "smesh", "get_subshapes", shape=part, sub_type="vertex",
                   where="all")["subshapes"]
    centres = [v["id"] for v in vertices if v["centre"][1] == pytest.approx(25)]
    assert len(centres) == 2
    _ok(c, "smesh", "name_subshapes", shape=part, ids=centres, name="hole_nodes")
    m = _ok(c, "smesh", "create_mesh", shape=part)["name"]
    _ok(c, "smesh", "mesh_surface", mesh=m, max_size=5)
    _ok(c, "smesh", "group_on_geometry", mesh=m, group="hole_nodes")
    r = _ok(c, "smesh", "compute", mesh=m)
    assert r["computed"] and not r["errors"]
    assert r["groups"]["hole_nodes"] == 2
    assert r["area"] == pytest.approx(5000)
