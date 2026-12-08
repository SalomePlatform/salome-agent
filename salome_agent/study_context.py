# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""Live study discovery and prompt formatting for pre-existing SALOME objects."""
import re


def fetch_existing_study(client) -> list[dict]:
    """Return non-owned objects currently in the SALOME study, best-effort."""
    if client is None or not hasattr(client, "list_study"):
        return []
    try:
        resp = client.list_study()
    except Exception:  # noqa: BLE001 — never abort a turn on a discovery error
        return []
    objs = resp.get("objects") if isinstance(resp, dict) else None
    if not isinstance(objs, list):
        return []
    return [o for o in objs if isinstance(o, dict) and o.get("owned") is False and o.get("name")]


def _fmt_entry(obj: dict) -> str:
    tags = [obj.get("component") or ""]
    if obj.get("kind"):
        tags.append(obj["kind"])
    vis = obj.get("visible")
    if vis is True:
        tags.append("visible")
    elif vis is False:
        tags.append("hidden")
    meta = ", ".join(t for t in tags if t)
    parent = f" (of {obj['parent']})" if obj.get("parent") else ""
    return f"- {obj['name']} [{meta}]{parent}"


def format_study_context(objects: list[dict], *, max_hidden: int = 30) -> str:
    """Format pre-existing study objects for planner/specialist prompts,
    listing visible objects first and capping hidden ones."""
    if not objects:
        return ""
    visible = [o for o in objects if o.get("visible") is True]
    unknown = [o for o in objects if o.get("visible") is None]
    hidden = [o for o in objects if o.get("visible") is False]

    lines = ["Objects already in the study (not built by this conversation; read-only):"]
    for o in visible + unknown:
        lines.append(_fmt_entry(o))
    for o in hidden[:max_hidden]:
        lines.append(_fmt_entry(o))
    extra = len(hidden) - max_hidden
    if extra > 0:
        lines.append(f"... and {extra} more hidden object(s)")
    return "\n".join(lines)


def _mentions_name(text: str, name: str) -> bool:
    return bool(re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text or ""))


def shaperstudy_cad_refusal(user_request: str, stages: list[dict],
                            existing: list[dict]) -> str | None:
    """Phase 1 (Option A): refuse CAD operations targeting existing SHAPERSTUDY
    objects until Phase 3 adds SHAPER Part attachment."""
    sh_names = [o["name"] for o in existing if o.get("component") == "SHAPERSTUDY"]
    if not sh_names:
        return None
    shaper_stages = [s for s in stages if s.get("module") == "shaper"]
    if not shaper_stages:
        return None
    combined = " ".join([user_request or ""] + [s.get("intent") or "" for s in shaper_stages])
    hit = [n for n in sh_names if _mentions_name(combined, n)]
    if not hit:
        return None
    listed = ", ".join(dict.fromkeys(hit))
    return (f"CAD operations on existing SHAPER objects ({listed}) are not supported yet "
            "(Phase 3). Meshing or inspecting them in SMESH is supported now.")
