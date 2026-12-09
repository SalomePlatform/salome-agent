# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""Skills: know-how written as SKILL.md files, handed to the stages that need it.

A skill is a folder holding a SKILL.md: a front matter block, then a Markdown
body.

    ---
    name: o-grid-mesh
    description: When to use it, in one or two sentences. The planner reads this.
    modules: shaper, smesh          # optional: the stages it may go to
    tools: [sketch_add, mesh_hexa]  # optional: tools to offer those stages
    ---
    # The steps, for the specialist that does the work

Where skills come from, later ones replacing earlier ones of the same name:
1. the skills shipped in this package (salome_agent/skills/<name>/SKILL.md);
2. each folder listed in SALOME_AGENT_USER_SKILLS (separated like PATH), in
   order: <folder>/<name>/SKILL.md, or <folder>/SKILL.md for a folder that is
   itself one skill.

The planner sees each skill's name and description and lists the ones a stage
should follow in that stage's "skills"; the stage's specialist gets their
bodies. A skill that does not load (no front matter, no name or description,
an unknown module) is skipped with a warning, never fatal.
"""
import os
import re
from dataclasses import dataclass
from pathlib import Path

from salome_agent.logs import log

ENV_VAR = "SALOME_AGENT_USER_SKILLS"
SKILL_FILE = "SKILL.md"
BUILTIN_DIR = Path(__file__).resolve().parent
MODULE_NAMES = ("geom", "shaper", "smesh")

_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}$")
_FRONT = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)(.*)\Z", re.DOTALL)
_KEY = re.compile(r"^([A-Za-z_][A-Za-z0-9_-]*)[ \t]*:[ \t]*(.*)$")
# A body past this is cut: it goes into a stage's prompt on every turn.
MAX_BODY_CHARS = 20_000
MAX_DESCRIPTION_CHARS = 1_024


@dataclass(frozen=True)
class Skill:
    name: str
    description: str
    body: str
    path: str
    # empty: any module
    modules: tuple = ()
    tools: tuple = ()
    builtin: bool = False

    def applies_to(self, module: str) -> bool:
        return not self.modules or module in self.modules


class SkillError(ValueError):
    pass


def _strip_comment(value: str) -> str:
    # "a, b  # note" -> "a, b"; a '#' with no space before it stays (e.g. "C#")
    return re.split(r"\s+#", value, maxsplit=1)[0].strip()


def _unquote(value: str) -> str:
    if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
        return value[1:-1]
    return value


def _parse_front(text: str) -> dict:
    """The small YAML subset a SKILL.md front matter needs, with no YAML
    dependency: `key: value`, a value continued on indented lines, `key: >` or
    `key: |` blocks, lists as `[a, b]`, `a, b` or `- a` lines."""
    out: dict = {}
    key = None
    for raw in text.splitlines():
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        m = _KEY.match(raw)
        if m and not raw[0].isspace():
            key, value = m.group(1).lower(), _strip_comment(m.group(2))
            out[key] = "" if value in (">", "|", ">-", "|-") else value
            continue
        if key is None:
            raise SkillError(f"front matter line outside any key: {raw.strip()!r}")
        line = raw.strip()
        if line.startswith("- "):
            prev = out[key]
            out[key] = (prev + ", " if prev else "") + _unquote(line[2:].strip())
        else:
            out[key] = (out[key] + " " if out[key] else "") + line
    return out


def _as_list(value) -> tuple:
    if not value:
        return ()
    value = value.strip()
    if value.startswith("[") and value.endswith("]"):
        value = value[1:-1]
    return tuple(v for v in (_unquote(p.strip()) for p in value.split(",")) if v)


def parse_skill(text: str, path: str = "<string>", builtin: bool = False) -> Skill:
    m = _FRONT.match(text.lstrip("﻿"))
    if not m:
        raise SkillError("no front matter: the file must start with a '---' line, "
                         "then name: and description:, then '---'")
    front, body = _parse_front(m.group(1)), m.group(2).strip()
    name = _unquote(front.get("name", "")).strip()
    if not name:
        raise SkillError("no name in the front matter")
    if not _NAME.match(name):
        raise SkillError(f"name {name!r} must be lowercase letters, digits and hyphens "
                         "(at most 64)")
    description = " ".join(_unquote(front.get("description", "")).split())
    if not description:
        raise SkillError("no description in the front matter: the planner picks a "
                         "skill by it")
    if len(description) > MAX_DESCRIPTION_CHARS:
        raise SkillError(f"description longer than {MAX_DESCRIPTION_CHARS} characters")
    modules = tuple(x.lower() for x in _as_list(front.get("modules")))
    bad = [x for x in modules if x not in MODULE_NAMES]
    if bad:
        raise SkillError(f"unknown module(s) {', '.join(bad)}: modules are "
                         f"{', '.join(MODULE_NAMES)}")
    if not body:
        raise SkillError("the body after the front matter is empty")
    if len(body) > MAX_BODY_CHARS:
        log.warning("skill %s: body cut to %d characters (%s)", name, MAX_BODY_CHARS, path)
        body = body[:MAX_BODY_CHARS]
    return Skill(name=name, description=description, body=body, path=path,
                 modules=modules, tools=_as_list(front.get("tools")), builtin=builtin)


def _files_in(folder: Path) -> list[Path]:
    """<folder>/SKILL.md, then <folder>/*/SKILL.md in name order."""
    found = [folder / SKILL_FILE] if (folder / SKILL_FILE).is_file() else []
    try:
        subs = sorted(p for p in folder.iterdir() if p.is_dir())
    except OSError as e:
        log.warning("skills: cannot read %s: %s", folder, e)
        return found
    return found + [p / SKILL_FILE for p in subs if (p / SKILL_FILE).is_file()]


def user_dirs(env: "dict | None" = None) -> list[Path]:
    value = (os.environ if env is None else env).get(ENV_VAR) or ""
    dirs = []
    for part in value.split(os.pathsep):
        if not part.strip():
            continue
        p = Path(os.path.expandvars(os.path.expanduser(part.strip())))
        if not p.is_dir():
            log.warning("skills: %s lists %s, which is not a folder; skipped", ENV_VAR, p)
            continue
        dirs.append(p)
    return dirs


def load_skills(env: "dict | None" = None, builtin_dir: "Path | None" = None) -> dict[str, Skill]:
    """Every skill by name: the shipped ones, then the user's, which replace a
    shipped skill of the same name."""
    skills: dict[str, Skill] = {}
    sources = [(builtin_dir or BUILTIN_DIR, True)] + [(d, False) for d in user_dirs(env)]
    for folder, builtin in sources:
        for f in _files_in(folder):
            try:
                skill = parse_skill(f.read_text(encoding="utf-8"), str(f), builtin)
            except (OSError, UnicodeDecodeError, SkillError) as e:
                log.warning("skills: %s skipped: %s", f, e)
                continue
            old = skills.get(skill.name)
            if old is not None:
                log.info("skills: %s (%s) replaces the one in %s", skill.name, f, old.path)
            skills[skill.name] = skill
    return skills


def catalogue(skills: dict[str, Skill]) -> str:
    """The planner's view: name, the stages a skill may go to, description."""
    if not skills:
        return ""
    lines = []
    for s in skills.values():
        where = f" [{', '.join(s.modules)}]" if s.modules else ""
        lines.append(f"- {s.name}{where}: {s.description}")
    return "\n".join(lines)


def stage_skill_names(stage_plan: dict) -> list[str]:
    raw = stage_plan.get("skills") or []
    if isinstance(raw, str):
        raw = [raw]
    return [n.strip() for n in raw if isinstance(n, str) and n.strip()]


def check_stage_skills(stages: list[dict], skills: dict[str, Skill]) -> list[dict]:
    """Keeps in each stage's "skills" only known skills meant for its module."""
    for i, s in enumerate(stages, 1):
        if not isinstance(s, dict) or "skills" not in s:
            continue
        kept = []
        for n in stage_skill_names(s):
            skill = skills.get(n)
            if skill is None:
                log.warning("planner gave stage %d an unknown skill %r; dropped", i, n)
            elif not skill.applies_to(s.get("module", "")):
                log.warning("planner gave %s stage %d the skill %s, meant for %s; dropped",
                            s.get("module"), i, n, ", ".join(skill.modules))
            elif n not in kept:
                kept.append(n)
        if kept:
            s["skills"] = kept
        else:
            s.pop("skills")
    return stages


def with_skill_tools(stage_plan: dict, skills: dict[str, Skill]) -> dict:
    """The stage plan with its skills' tools added to its "tools" hint, so its
    specialist is offered them from the start."""
    extra = [t for n in stage_skill_names(stage_plan) if n in skills
             for t in skills[n].tools]
    if not extra:
        return stage_plan
    hinted = [h for h in (stage_plan.get("tools") or []) if isinstance(h, str)]
    return {**stage_plan, "tools": list(dict.fromkeys(hinted + extra))}


def skills_block(stage_plan: dict, skills: dict[str, Skill]) -> str | None:
    """The bodies of the skills a stage was given, for its specialist."""
    chosen = [skills[n] for n in stage_skill_names(stage_plan) if n in skills]
    if not chosen:
        return None
    parts = ["Skills for this stage. Each is a tested way to do this kind of job: "
             "follow its steps, using the stage's own dimensions. Where it describes "
             "work that belongs to another stage, leave that work to that stage."]
    parts += [f'<skill name="{s.name}">\n{s.body}\n</skill>' for s in chosen]
    return "\n\n".join(parts)
