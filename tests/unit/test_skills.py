# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import os
from unittest.mock import MagicMock

import pytest

from salome_agent import skills as sk
from salome_agent.skills import (ENV_VAR, SkillError, catalogue, check_stage_skills,
                                 load_skills, parse_skill, skills_block, with_skill_tools)


def _write(folder, name, text):
    d = folder / name
    d.mkdir(parents=True)
    (d / "SKILL.md").write_text(text, encoding="utf-8")
    return d / "SKILL.md"


def _md(name="my-skill", description="Does a thing.", extra="", body="# Steps\n1. do it"):
    return f"---\nname: {name}\ndescription: {description}\n{extra}---\n{body}\n"


def _env(*dirs):
    return {ENV_VAR: os.pathsep.join(str(d) for d in dirs)}


# --- parsing -----------------------------------------------------------------

def test_parse_a_minimal_skill():
    s = parse_skill(_md())
    assert (s.name, s.description, s.body) == ("my-skill", "Does a thing.", "# Steps\n1. do it")
    assert s.modules == () and s.tools == () and s.applies_to("geom")


def test_parse_folded_description_lists_and_comments():
    s = parse_skill("---\nname: x\ndescription: >\n  first line\n  second line\n"
                    "modules: [shaper, SMESH]  # where\ntools:\n  - make_face\n  - extrude\n"
                    "---\nbody\n")
    assert s.description == "first line second line"
    assert s.modules == ("shaper", "smesh")
    assert s.tools == ("make_face", "extrude")
    assert s.applies_to("smesh") and not s.applies_to("geom")


def test_quoted_values_are_unquoted():
    s = parse_skill('---\nname: "q"\ndescription: \'a: b\'\nmodules: geom, smesh\n---\nb')
    assert s.name == "q" and s.description == "a: b" and s.modules == ("geom", "smesh")


@pytest.mark.parametrize("text, words", [
    ("# no front matter\n", "no front matter"),
    (_md(name=""), "no name"),
    (_md(name="Bad Name"), "lowercase"),
    (_md(description=""), "no description"),
    (_md(extra="modules: gmsh\n"), "unknown module"),
    (_md(body=""), "body"),
])
def test_bad_skills_are_refused(text, words):
    with pytest.raises(SkillError, match=words):
        parse_skill(text)


def test_a_long_body_is_cut():
    s = parse_skill(_md(body="x" * (sk.MAX_BODY_CHARS + 10)))
    assert len(s.body) == sk.MAX_BODY_CHARS


# --- loading -------------------------------------------------------------------

def test_builtin_skills_load():
    skills = load_skills(env={})
    assert {"o-grid-mesh", "hole-to-node"} <= set(skills)
    assert all(s.builtin for s in skills.values())
    assert skills["o-grid-mesh"].modules == ("shaper", "smesh")
    assert skills["hole-to-node"].modules == ("geom", "smesh")


def test_builtin_skill_tools_are_real_tools_of_their_modules():
    import importlib
    for s in load_skills(env={}).values():
        known = {t["name"] for m in s.modules
                 for t in importlib.import_module(f"executor.{m}").list_tools()}
        assert set(s.tools) <= known, (s.name, set(s.tools) - known)


def test_user_skills_add_and_replace(tmp_path):
    builtin, user = tmp_path / "builtin", tmp_path / "user"
    _write(builtin, "a", _md(name="a", description="shipped a"))
    _write(builtin, "b", _md(name="b", description="shipped b"))
    path = _write(user, "a", _md(name="a", description="mine"))
    _write(user, "c", _md(name="c", description="new"))
    skills = load_skills(env=_env(user), builtin_dir=builtin)
    assert list(skills) == ["a", "b", "c"]
    assert skills["a"].description == "mine" and skills["a"].path == str(path)
    assert not skills["a"].builtin and skills["b"].builtin


def test_several_user_folders_later_wins_and_a_folder_can_be_one_skill(tmp_path):
    one, two = tmp_path / "one", tmp_path / "two"
    _write(one, "x", _md(name="x", description="first"))
    two.mkdir()
    (two / "SKILL.md").write_text(_md(name="x", description="second"))
    skills = load_skills(env=_env(one, two), builtin_dir=tmp_path / "none")
    assert skills["x"].description == "second"


def test_a_broken_skill_or_a_missing_folder_is_skipped(tmp_path, caplog):
    user = tmp_path / "user"
    _write(user, "bad", "no front matter")
    _write(user, "good", _md(name="good"))
    skills = load_skills(env=_env(user, tmp_path / "missing"), builtin_dir=tmp_path / "none")
    assert list(skills) == ["good"]
    assert "bad" in caplog.text and "missing" in caplog.text


def test_unset_env_gives_only_builtin(tmp_path):
    _write(tmp_path, "a", _md(name="a"))
    assert list(load_skills(env={}, builtin_dir=tmp_path)) == ["a"]
    assert list(load_skills(env={ENV_VAR: ""}, builtin_dir=tmp_path)) == ["a"]


# --- stage plumbing ----------------------------------------------------------------

def _skills():
    return {"g": parse_skill(_md(name="g", description="grid", extra="modules: shaper, smesh\n"
                                 "tools: mesh_hexa, edge_segments\n", body="GRID STEPS")),
            "any": parse_skill(_md(name="any", description="anything", body="ANY STEPS"))}


def test_catalogue_lists_name_modules_and_description():
    text = catalogue(_skills())
    assert "- g [shaper, smesh]: grid" in text and "- any: anything" in text
    assert catalogue({}) == ""


def test_check_stage_skills_drops_unknown_and_wrong_module():
    stages = [{"module": "smesh", "skills": ["g", "nope", "g"]},
              {"module": "geom", "skills": ["g"]},
              {"module": "geom", "skills": "any"},
              {"module": "shaper"}]
    out = check_stage_skills(stages, _skills())
    assert out[0]["skills"] == ["g"]
    assert "skills" not in out[1]
    assert out[2]["skills"] == ["any"]
    assert "skills" not in out[3]


def test_skill_tools_join_the_stage_hint():
    p = with_skill_tools({"module": "smesh", "tools": ["compute", "mesh_hexa"],
                          "skills": ["g"]}, _skills())
    assert p["tools"] == ["compute", "mesh_hexa", "edge_segments"]
    plain = {"module": "smesh"}
    assert with_skill_tools(plain, _skills()) is plain


def test_skills_block_carries_the_bodies():
    block = skills_block({"skills": ["g", "any", "gone"]}, _skills())
    assert '<skill name="g">\nGRID STEPS\n</skill>' in block
    assert "ANY STEPS" in block and "gone" not in block
    assert skills_block({"skills": []}, _skills()) is None
    assert skills_block({}, _skills()) is None


# --- planner and graph -----------------------------------------------------------------

def test_planner_is_told_the_skills_and_keeps_valid_ones():
    from salome_agent.nodes.planner import plan
    llm = MagicMock()
    llm.chat.return_value = {"stages": [
        {"module": "shaper", "intent": "cylinder blocks", "params": {}, "inputs": [],
         "skills": ["g"]},
        {"module": "smesh", "intent": "hexa", "params": {}, "inputs": [],
         "skills": ["g", "unknown"]}]}
    stages = plan("o-grid mesh of a cylinder", llm, skills=_skills())
    system = llm.chat.call_args.kwargs["messages"][0]["content"]
    assert '"skills"' in system and "- g [shaper, smesh]: grid" in system
    assert [s["skills"] for s in stages] == [["g"], ["g"]]


def test_planner_without_skills_says_nothing_about_them():
    from salome_agent.nodes.planner import plan
    llm = MagicMock()
    llm.chat.return_value = {"stages": [{"module": "shaper", "intent": "box", "params": {},
                                         "inputs": [], "skills": ["g"]}]}
    stages = plan("a box", llm)
    assert "Skills are tested procedures" not in llm.chat.call_args.kwargs["messages"][0]["content"]
    assert "skills" not in stages[0]


def test_stage_node_hands_the_skill_to_the_specialist(monkeypatch, tmp_path):
    from salome_agent import graph
    from salome_agent.specialists.tool_specialist import ToolSpecialist

    _write(tmp_path, "g", _md(name="g", description="grid", extra="tools: mesh_hexa\n",
                              body="GRID STEPS"))
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    captured = {}

    def fake_run(self, stage_plan, llm, client, iteration_cap, *, blocks=(), **kw):
        captured.update(blocks=blocks, stage_plan=stage_plan)
        return {"call_log": [], "result_names": ["shape_1"]}

    monkeypatch.setattr(ToolSpecialist, "run", fake_run)
    state = {"stage_idx": 0,
             "plan": [{"module": "geom", "intent": "x", "params": {}, "inputs": [],
                       "skills": ["g"]}],
             "stages": {0: {"module": "geom", "status": "pending"}},
             "config": {"policy": {"tool_iteration_cap": 5, "on_stage_failure": "abort"}},
             "last_error": None}
    graph._run_stage_node(state, {"configurable": {"llm_client": MagicMock(),
                                                   "executor_client": None}})
    assert any("GRID STEPS" in b for b in captured["blocks"])
    assert "mesh_hexa" in captured["stage_plan"]["tools"]
    # the stored plan is untouched: the tools are added for the run only
    assert "tools" not in state["plan"][0]


def test_list_skills_shows_builtin_and_user(monkeypatch, tmp_path, capsys):
    from salome_agent.cli import main
    _write(tmp_path, "mine", _md(name="mine", description="my own"))
    monkeypatch.setenv(ENV_VAR, str(tmp_path))
    assert main(["--list-skills"]) == 0
    out = capsys.readouterr().out
    assert "o-grid-mesh [shaper, smesh]  (built-in)" in out
    assert "mine" in out and "my own" in out and str(tmp_path) in out


def test_a_request_is_still_required_without_list_skills():
    from salome_agent.cli import parse_args
    with pytest.raises(SystemExit):
        parse_args([])
