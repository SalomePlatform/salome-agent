# Skills

A skill is a tested procedure for one kind of job, such as an O-grid mesh of a cylinder. It is
written in Markdown in a `SKILL.md` file. When a request matches a skill, the planner gives the
skill to the stages that do that work. Each of those stages then gets the skill's steps along with
its own job.

- [Built-in skills](#built-in-skills)
- [Adding your own: `SALOME_AGENT_USER_SKILLS`](#adding-your-own-salome_agent_user_skills)
- [Writing a SKILL.md](#writing-a-skillmd)
- [How a skill reaches a stage](#how-a-skill-reaches-a-stage)

## Built-in skills

| Skill | Stages | What it does |
|---|---|---|
| `o-grid-mesh` | shaper, smesh | O-grid of a cylinder, disk or pipe section: an inner square plus four curved blocks, meshed with hexahedra (3D) or quadrangles (2D) |
| `hole-to-node` | geom, smesh | Shell mesh of a plate with its holes left out and one node at each hole centre, grouped for the solver |

They live in [`salome_agent/skills/`](../salome_agent/skills). The live tests in
`tests/salome/test_skill_recipes_live.py` run each skill's steps with the real tools.

## Adding your own: `SALOME_AGENT_USER_SKILLS`

Put your skills in a folder, one subfolder per skill, and name that folder in
`SALOME_AGENT_USER_SKILLS`:

```
~/salome-skills/
├── flange-mesh/
│   └── SKILL.md
└── weld-groups/
    └── SKILL.md
```

```bash
export SALOME_AGENT_USER_SKILLS=~/salome-skills
salome-agent --list-skills      # check what was found
```

- To use several folders, separate them with `:` (`;` on Windows), as in `PATH`.
- A folder may also be a single skill, with its `SKILL.md` directly inside.
- If two skills have the same name, the one found last is used: a user skill replaces a built-in
  skill of the same name, and a later folder replaces an earlier one. To change a built-in skill,
  copy it into your folder and edit the copy.
- A skill that cannot be read is skipped with a warning, and the run goes on. This covers a
  missing `name` or `description` and an unknown module.
- Skills are read at the start of each run, so edits take effect on the next run without a restart.
- With the salome-agent-gui plugin, set the variable in the environment that starts SALOME.

## Writing a SKILL.md

```markdown
---
name: flange-mesh
description: >
  Hexahedral mesh of a bolted flange: ... Use it when the request asks for ...
  Two stages: one SHAPER stage ..., one SMESH stage ...
modules: shaper, smesh
tools: partition, mesh_hexa, edge_segments
---
# Flange mesh

## CAD stage (SHAPER)
1. ...

## Mesh stage (SMESH)
1. ...
```

| Key | Required | Meaning |
|---|---|---|
| `name` | yes | Lowercase letters, digits and hyphens, at most 64 characters. Stages refer to the skill by this name. |
| `description` | yes | At most 1024 characters. **This is the only part the planner reads**, so it decides whether the skill is used. Say what the skill does, when to use it, and how its work is split into stages. |
| `modules` | no | The modules whose stages may get the skill: `geom`, `shaper`, `smesh`. Leave it out to allow all of them. The planner may not give the skill to a stage of any other module. |
| `tools` | no | Tools to offer the skill's stages from their first turn. Without this, a stage starts with a few tools and loads the rest when it needs them. |

The body goes to the specialist that runs the stage. Write it for that specialist:

- Use the tool names and arguments it has. `salome-agent` mesh and CAD stages call tools, not
  `geompy` or `smesh` code.
- Give one section per stage. Each stage gets the whole body and is told to do only its own part.
- Say how to check each step, so the specialist can catch a mistake early. Give numbers the tool
  replies will show: region counts, face counts, element counts.
- Name the errors that can happen and how to fix each one.
- Keep the body short: it is sent on every turn of the stage, and anything past 20,000
  characters is cut.

Front matter is a small YAML subset: `key: value`, `key: >` with indented lines, and lists written
as `a, b`, `[a, b]` or `- a` lines.

## How a skill reaches a stage

1. At the start of a run, the planner gets a list of the skills, with each one's name, modules and
   description. It can add `"skills": ["o-grid-mesh"]` to any stage.
2. The planner's choices are then checked. An unknown skill name is dropped, and so is a skill
   given to a stage whose module it does not allow.
3. The plan you approve shows each stage's skills, for example
   `2. [smesh] hexahedral O-grid mesh (skills: o-grid-mesh)`. With `[e]dit` you can add a skill
   to a stage or remove one.
4. Each of those stages gets the skill's body in its first message. The skill's `tools` are added
   to the tools it starts with.

To make sure a skill is used, name it in your request, for example
`"an O-grid hexa mesh of a 100 mm cylinder, D 50 (use the o-grid-mesh skill)"`.
