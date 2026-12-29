# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import json

from salome_agent.build_graph import GraphError, _num
from salome_agent.modules import ModuleSpec, Terminator
from salome_agent.replay import ReplayFailed, apply_delete, apply_edit
from salome_agent.modules import spec_for
from salome_agent.specialists.geom import _compact_result
from salome_agent.specialists.tool_specialist import ToolSpecialist

AMEND_SYSTEM_PROMPT = """You amend a CAD model the user is building with you in
a live SALOME study. The model is a build graph: each node is one tool call,
shown as `id  name = tool(args)  <- the nodes it uses`. Study names are the
handles; node ids are what edit_arg and delete_node take.

To change something that exists, call edit_arg on the node that made it —
"make the roof taller" is an edit of the roof node's height argument, not a
new shape. The node and everything built on it is rebuilt immediately with
the same names, and you get the rebuilt shapes' measurements back. edit_arg
only changes literal values. To change which shapes a node uses, delete_node
it and build the replacement with the {module} tools.

To add something, call the {module} tools as usual; they are added to the graph.
Measure before you place anything relative to an existing shape. Lengths are
millimetres; angles are degrees.

Meshes are part of the model. Editing a shape rebuilds the SMESH nodes built
on it. To mesh or remesh, use the SMESH tools; if they are not in your list,
call load_tools with the category smesh.

To rename an object in the SALOME Object Browser (a CAD shape, sketch, group,
mesh, or a pre-existing study object), call rename_object(name, new_name).

Never call delete_node unless the user asked to remove or replace something.
A request for a new object ("make me a prism") is added alongside what is
already there, not swapped in. If you cannot tell whether they want to
add or replace, change nothing and ask.

Do only what the user asked. If the request could mean two different nodes,
change nothing and call finish_turn with your question in `question`. If the
request is too big to express as edits plus a few new shapes (a whole new
assembly, a different object), call replan before changing anything.

Each turn: state your reasoning in at most 2-3 sentences, then call one or
more tools. When the change is done, call finish_turn(summary) with one
sentence saying what changed.

You are given only a subset of the {module} and SMESH tools. If you need one
that is not in your list, call load_tools with its name or category."""

_LITERAL_HELP = ('the new value as a JSON literal, e.g. 120, 7.5, [0, 0, 1] or "OZ"')

EDIT_ARG_DEF = {
    "name": "edit_arg", "category": "amend",
    "description": ("Change one literal argument of an existing node; the node and "
                    "everything built on it are rebuilt with the same names."),
    "parameters": {"type": "object", "properties": {
        "node": {"type": "string", "description": "node id, e.g. n2"},
        "param": {"type": "string", "description": "argument name as shown in the build graph"},
        "value": {"type": "string", "description": _LITERAL_HELP}},
        "required": ["node", "param", "value"]}}

DELETE_NODE_DEF = {
    "name": "delete_node", "category": "amend",
    "description": "Remove a node and every node built on it, from the model and the study.",
    "parameters": {"type": "object", "properties": {
        "node": {"type": "string", "description": "node id, e.g. n4"}},
        "required": ["node"]}}

RENAME_OBJECT_DEF = {
    "name": "rename_object", "category": "amend",
    "description": ("Rename an object in the SALOME Object Browser (a CAD shape, sketch, "
                    "group, mesh, or pre-existing study object). Session handles still "
                    "work in later calls."),
    "parameters": {"type": "object", "properties": {
        "name": {"type": "string", "description": "published handle or current name in the study"},
        "new_name": {"type": "string", "description": "new name in the Object Browser"},
        "component": {"type": "string",
                      "description": "study component (GEOM, SHAPERSTUDY, SMESH, ...), only if two "
                                     "components share the object name, or for an object "
                                     "outside GEOM, SHAPER and SMESH"}},
        "required": ["name", "new_name"]}}

REREAD_IMAGE_DEF = {
    "name": "reread_image", "category": "amend",
    "description": ("Read the user's reference image(s) again with their correction. "
                    "Returns the new reading, which replaces the old one."),
    "parameters": {"type": "object", "properties": {
        "correction": {"type": "string",
                       "description": "what the user says was misread, in their words"},
        "turn": {"type": "integer",
                 "description": "the turn the image came with; default the latest"}},
        "required": ["correction"]}}

LOOK_AT_VIEW_DEF = {
    "name": "look_at_view", "category": "amend",
    "description": ("Take a picture of the SALOME viewer as the user sees it now and ask "
                    "the image-analysis agent a question about it. The reference "
                    "image(s), if any, go with it for comparison."),
    "parameters": {"type": "object", "properties": {
        "question": {"type": "string"}},
        "required": ["question"]}}

REREAD_HELP = ("If the user says an attached image was read wrong, call reread_image with "
               "what they say before changing the model; it returns the new reading.")
LOOK_HELP = ("You only get measurements, not the picture the user sees. When the user says "
             "something looks wrong, is missing or is extra in the viewer, call "
             "look_at_view with a question about it before changing anything.")
UNCHANGED_REFUSAL = ("Nothing in the model changed this turn (any edits were undone or "
                     "failed). If that is what you meant, call finish_turn again and say in "
                     "summary that nothing changed and why; otherwise make the change.")
UNCHANGED_PREFIX = "No change to the model. "
# calls that never change the model: an unchanged turn made only of these is an answer
_LOOKS = frozenset({"load_tools", "reread_image", "look_at_view"})

FINISH_TURN = Terminator(
    name="finish_turn",
    schema={"type": "object", "properties": {
        "summary": {"type": "string", "description": "one sentence: what changed"},
        "question": {"type": "string",
                     "description": "only if you changed nothing because the request was "
                                    "ambiguous: your question to the user"}},
        "required": ["summary"]},
    description="End this turn.",
    handle=lambda args, call_log: {"summary": args.get("summary") or "",
                                   "question": args.get("question") or None})

REPLAN = Terminator(
    name="replan",
    schema={"type": "object", "properties": {
        "reason": {"type": "string"},
        "image_turn": {"type": "integer",
                       "description": "only if the user said which turn's reference image "
                                      "the new plan should follow"}},
        "required": ["reason"]},
    description=("Hand this request to the planner because it is too big for edits. "
                 "Call it before changing anything."),
    handle=lambda args, call_log: {"replan": args.get("reason") or "",
                                   **({"image_turn": args["image_turn"]}
                                      if args.get("image_turn") is not None else {})})


def _literal(value):
    if isinstance(value, str):
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def _call(client, module: str, name: str, args: dict) -> dict:
    if module == "geom":
        return client.call_tool(name, args)
    return client.call_tool(name, args, module=module)


class AmendSession:
    """`module` is the CAD module whose tools this turn adds shapes with; the
    SMESH tools come with it."""

    def __init__(self, graph, client, turn: int, module: str = "geom", *, llm=None,
                 images=None, readings=None, view: bool = False, fix_retries: int = 2,
                 existing_study: list[dict] | None = None):
        self.graph = graph
        self._start = graph.to_dict()
        # turn index -> {"request", "images"}: reference images reread_image reads again
        self.images = dict(images or {})
        # turn index -> the latest reading of that turn's images
        self.readings = dict(readings or {})
        self.view = view
        self.llm = llm
        self.fix_retries = fix_retries
        self.existing_study: list[dict] = [dict(o) for o in (existing_study or ())]
        self.rereads: list[tuple[int, dict]] = []
        self.tried_change = False
        self.study_changed = False
        self._told_unchanged = False
        self.tool_category: dict[str, str] = {}
        self.client = client
        self.turn = turn
        self.module = module
        self.events: list[dict] = []
        self._blocks: dict[str, str] = {}
        # tool name -> the module that runs it (tools_for fills it).
        self.tool_module: dict[str, str] = {}
        self.meshed = any(n.module == "smesh" for n in graph.nodes.values())
        # The SMESH how-to went out (system prompt, or the first SMESH load_tools).
        self.smesh_told = self.meshed
        self._last_module = module

    def _amend_block(self, module: str) -> str:
        """One block per module per turn; the CAD block goes before the SMESH
        one, since a mesh uses the CAD shapes and never the other way round."""
        if module not in self._blocks:
            before = self._blocks.get("smesh") if module != "smesh" else None
            label = f"turn {self.turn + 1}: amend"
            if module == "smesh":
                label += " (SMESH)"
            self._blocks[module] = self.graph.add_block(self.turn, label, module, [],
                                                        before=before)
        return self._blocks[module]

    def _measure(self, ids) -> dict | None:
        by_module: dict[str, list] = {}
        for nid in ids:
            if nid in self.graph.nodes:
                node = self.graph.nodes[nid]
                by_module.setdefault(node.module, []).extend(node.published)
        out = {}
        for module, names in by_module.items():
            if names:
                m = _call(self.client, module, "measure", {"names": names})
                if m.get("ok"):
                    out.update(m.get("measurements") or {})
        return out or None

    def unchanged(self) -> bool:
        return self.graph.to_dict() == self._start and not self.study_changed

    def gate(self, args, call_log, shape_infos) -> str | None:
        """Refuses, once, a finish_turn after an attempted change that left the
        model as it was."""
        if args.get("question") or not self.tried_change or self._told_unchanged:
            return None
        if not self.unchanged():
            return None
        self._told_unchanged = True
        return UNCHANGED_REFUSAL

    def finish(self, args, call_log) -> dict:
        summary = args.get("summary") or ""
        question = args.get("question") or None
        if not question and self.unchanged():
            summary = UNCHANGED_PREFIX + summary
        return {"summary": summary, "question": question}

    def _reread(self, args: dict) -> dict:
        from salome_agent.nodes.vision import describe_images
        from salome_agent.nodes.vision_spec import amend_block
        shown = args.get("turn")
        try:
            turn = max(self.images) if shown in (None, "") else int(shown) - 1
        except (TypeError, ValueError):
            turn = None
        if turn not in self.images:
            have = ", ".join(str(t + 1) for t in sorted(self.images))
            return {"ok": False, "error": f"no image came with turn {shown}; images came "
                                          f"with turn(s) {have}"}
        src = self.images[turn]
        spec = describe_images(src["request"], src["images"], self.llm,
                               fix_retries=self.fix_retries,
                               earlier=self.readings.get(turn),
                               correction=args.get("correction") or "")
        self.readings[turn] = spec
        self.rereads.append((turn, spec))
        return {"ok": True, "turn": turn + 1, "reading": amend_block(spec)}

    def _look(self, args: dict) -> dict:
        from salome_agent.nodes.vision import ask_about_view
        r = self.client.view_image()
        if not r.get("ok"):
            return {"ok": False, "error": r.get("error") or "no picture of the view"}
        refs = [u for t in sorted(self.images) for u in self.images[t]["images"]]
        return {"ok": True, "answer": ask_about_view(args.get("question") or "",
                                                     r["image"], refs, self.llm)}

    def _resolve_graph_owner(self, raw_name: str) -> tuple[str, str] | None:
        """Return (module, canonical_handle) if `raw_name` belongs to this build graph."""
        nid = self.graph.owner(raw_name)
        if nid is not None:
            return self.graph.nodes[nid].module, raw_name
        dnames = display_names_of(self.graph)
        for var, disp in dnames.items():
            if disp == raw_name:
                nid = self.graph.owner(var)
                if nid is not None:
                    return self.graph.nodes[nid].module, var
        for nid in sorted(self.graph.nodes, key=_num):
            node = self.graph.nodes[nid]
            if node.module == "smesh" and node.tool in ("group_on_geometry", "groups_from_geometry"):
                mesh = node.tool_args.get("mesh")
                group = node.tool_args.get("group")
                if raw_name == group or (mesh and group and raw_name == f"{mesh}_{group}"):
                    return "smesh", raw_name
        return None

    def _resolve_existing_study(self, raw_name: str, component: str | None = None):
        """Find a pre-existing study object in `self.existing_study`, disambiguating
        by component or visibility as backend.resolve_study_object does."""
        matches = [o for o in self.existing_study if o.get("name") == raw_name]
        if component:
            matches = [o for o in matches if o.get("component") == component]
        if len(matches) <= 1:
            return matches[0] if matches else None, None
        vis = [o for o in matches if o.get("visible") is True]
        if len(vis) == 1:
            return vis[0], None
        comps = ", ".join(dict.fromkeys(str(o.get("component") or "?") for o in matches))
        return None, (f"multiple study objects are named {raw_name!r} (in {comps}); "
                      "pass component to pick one")

    def _rename(self, args: dict) -> dict:
        raw_name, new_name = args.get("name"), args.get("new_name")
        component = args.get("component")
        owned = self._resolve_graph_owner(raw_name)
        if owned is not None:
            mod, canonical = owned
            self._last_module = mod
            call_args = {"name": canonical, "new_name": new_name}
            r = _call(self.client, mod, "rename_object", call_args)
            if r.get("ok") and r.get("records"):
                bid = self._amend_block(mod)
                nid = self.graph.append(bid, "rename_object", call_args, r["records"],
                                        self.turn, module=mod)
                self.events.append({
                    "event": "graph_edit", "op": "rename", "node": nid, "param": None,
                    "old": r.get("old_name") or raw_name, "new": r.get("new_name") or new_name})
                r = {**r, "node": nid, "changed": True}
            return r

        entry, err = self._resolve_existing_study(raw_name, component=component)
        if err:
            return {"ok": False, "error": err}
        if entry is not None:
            comp = entry.get("component")
            kind = entry.get("kind") or ""
            mod = ("geom" if comp == "GEOM" else
                   "shaper" if comp in ("SHAPER", "SHAPERSTUDY") else
                   "smesh" if comp == "SMESH" else None)
            if mod is not None:
                self._last_module = mod
                call_args = {"name": raw_name, "new_name": new_name}
                if kind in ("mesh_group", "submesh") and entry.get("parent"):
                    call_args["mesh"] = entry["parent"]
                r = _call(self.client, mod, "rename_object", call_args)
                if r.get("ok") and r.get("records"):
                    bid = self._amend_block(mod)
                    nid = self.graph.append(bid, "rename_object", call_args, r["records"],
                                            self.turn, module=mod)
                    entry["name"] = r.get("new_name") or new_name
                    for o in self.existing_study:
                        if o.get("component") == comp and o.get("parent") == raw_name:
                            o["parent"] = entry["name"]
                    self.events.append({
                        "event": "graph_edit", "op": "rename", "node": nid, "param": None,
                        "old": r.get("old_name") or raw_name, "new": r.get("new_name") or new_name})
                    r = {**r, "node": nid, "changed": True}
                return r

        r = self.client.rename(raw_name, new_name, component=component)
        if r.get("ok"):
            self.study_changed = True
            if entry is not None:
                entry["name"] = r.get("new_name") or new_name
            self.events.append({
                "event": "graph_edit", "op": "rename", "node": None, "param": None,
                "old": r.get("old_name") or raw_name, "new": r.get("new_name") or new_name})
            return {**r, "changed": True, "in_script": False,
                    "note": "study object renamed in the live study only: not part of "
                            "result.py, and /undo does not take it back"}
        return r

    def execute(self, client, name: str, args: dict) -> dict:
        self._last_module = self.module
        if name not in _LOOKS and self.tool_category.get(name) != "query":
            self.tried_change = True
        if name == "reread_image":
            return self._reread(args)
        if name == "look_at_view":
            return self._look(args)
        if name == "rename_object":
            return self._rename(args)
        try:
            if name == "edit_arg":
                node, param = args["node"], args["param"]
                value = _literal(args["value"])
                old = self.graph.nodes[node].tool_args.get(param) if node in self.graph.nodes else None
                self.graph, ids = apply_edit(self.client, self.graph, node, param, value)
                self.events += [{"event": "graph_edit", "op": "edit", "node": node,
                                 "param": param, "old": old, "new": value},
                                {"event": "replay", "nodes": ids}]
                return {"ok": True, "changed": True, "edited": node, "rebuilt": ids,
                        "measurements": self._measure(ids)}
            if name == "delete_node":
                before = self.graph
                self.graph, ids = apply_delete(self.client, self.graph, args["node"])
                self.events.append({"event": "graph_edit", "op": "delete", "node": args["node"],
                                    "param": None, "old": ids, "new": None})
                out = {"ok": True, "changed": True, "deleted": ids}
                note = _other_module_note(before, args["node"], ids)
                if note:
                    out["note"] = note
                return out
        except GraphError as e:
            return {"ok": False, "error": str(e)}
        except ReplayFailed as e:
            return {"ok": False, "error": f"{e} — the model was restored to before this edit"}
        module = self._last_module = self.tool_module.get(name, self.module)
        r = _call(self.client, module, name, args)
        if r.get("ok") and r.get("records") and not self._recompute(module, name, args):
            bid = self._amend_block(module)
            nid = self.graph.append(bid, name, args, r["records"], self.turn, module=module)
            if module == "smesh" and name == "create_mesh":
                # SMESH publishes nothing: a mesh reaches result.py as a result name
                # of its block, as finish_stage gives a planned SMESH stage.
                block = next(b for b in self.graph.blocks if b.id == bid)
                block.result_names += self.graph.nodes[nid].out_vars
            self.events.append({"event": "graph_edit", "op": "append", "node": nid,
                                "param": None, "old": None, "new": name})
            r = {**r, "node": nid}
        return r


    def _recompute(self, module: str, name: str, args: dict) -> bool:
        """A compute of a mesh nothing touched since its last compute: it changes
        nothing, so it stays out of the graph and result.py."""
        if module != "smesh" or name != "compute":
            return False
        mesh = args.get("mesh")
        touched = [n for n in self.graph.nodes.values()
                   if mesh in n.out_vars or any(r.get("recv") == mesh for r in n.records)]
        return bool(touched) and max(touched, key=lambda n: _num(n.id)).tool == "compute"

    def render(self, result: dict) -> str:
        if self._last_module == "smesh":
            return spec_for("smesh").render_result(result)
        return _render(result) if self.module == "geom" else _render_shaper(result)

    def load_note(self, added) -> str | None:
        """The SMESH how-to, once, with the first load_tools that brings SMESH tools."""
        if self.smesh_told or not any(self.tool_module.get(n) == "smesh" for n in added):
            return None
        self.smesh_told = True
        return "\n\n" + _smesh_howto()


def _other_module_note(before, node_id: str, ids) -> str | None:
    """Says which nodes of another module a delete took with it, by their names."""
    module = before.nodes[node_id].module
    other = [before.nodes[i] for i in ids if before.nodes[i].module != module]
    if not other:
        return None
    names = list(dict.fromkeys(p for n in other for p in (n.published or n.out_vars)))
    mods = " and ".join(dict.fromkeys(n.module.upper() for n in other))
    named = f" ({', '.join(names)})" if names else ""
    return (f"This also removed the {mods} nodes {', '.join(n.id for n in other)}{named}, "
            f"which were built on what you deleted. Rebuild them on the new shape with "
            f"the {mods} tools unless the user asked to remove them.")


def _smesh_howto() -> str:
    return ("How the SMESH tools work (in this turn finish_turn ends it, "
            "not finish_stage):\n\n" + spec_for("smesh").prompt("final"))


_AMEND_KEYS = ("node", "edited", "rebuilt", "deleted", "note", "measurements", "turn",
               "reading", "answer", "old_name", "new_name")


def _render(result: dict) -> str:
    out = _compact_result(result)
    for k in _AMEND_KEYS:
        if result.get(k) is not None:
            out[k] = result[k]
    return str(out)


def _render_shaper(result: dict) -> str:
    hidden = {"records", "result_shape", "shape_info"}
    out = {k: v for k, v in result.items() if k not in hidden}
    return str(out)


def render_transcript(history) -> str:
    turns = [e for e in history if e.get("event") == "turn"][-10:]
    return "\n".join(f"turn {e['turn'] + 1} ({e.get('status')}): {e.get('text')} -> "
                     f"{e.get('summary') or ''}"
                     + "".join(f"\n  warning: {w}" for w in e.get("warnings") or ())
                     for e in turns)


def display_names_of(graph) -> dict[str, str]:
    """Latest display name per internal handle recorded in `graph`."""
    names: dict[str, str] = {}
    for nid in sorted(graph.nodes, key=_num):
        node = graph.nodes[nid]
        if node.tool == "rename_object":
            new_name = node.tool_args.get("new_name")
            if not new_name:
                continue
            target = next((r["recv"] for r in node.records if r.get("recv")), None)
            target = target or node.tool_args.get("name")
            if target:
                names[target] = new_name
    return names


def _snapshot(client, graph) -> str | None:
    if client is None:
        return None
    from salome_agent.specialists.shaper import _upstream_line
    dnames = display_names_of(graph)
    lines = []
    for b in graph.blocks:
        names = b.result_names or [p for n in graph.block_nodes(b.id) for p in n.published]
        if not names or b.module not in ("geom", "shaper"):
            continue
        m = _call(client, b.module, "measure", {"names": names})
        if not m.get("ok"):
            continue
        for n, d in (m.get("measurements") or {}).items():
            if not d or d.get("concealed"):
                continue
            label = f"{n} [named {dnames[n]!r}]" if n in dnames and dnames[n] != n else n
            if b.module == "geom":
                lines.append(f"  {label} — bbox {d['bbox']}, size {d['size']}, centre {d['centre']}")
            else:
                lines.append(_upstream_line(label, d))
    return "Current study, measured now:\n" + "\n".join(lines) if lines else None


def _prompt(module: str, cadence: str, meshed: bool = False, reread: bool = False,
            view: bool = False) -> str:
    text = AMEND_SYSTEM_PROMPT.format(module=module)
    if reread:
        text += "\n\n" + REREAD_HELP
    if view:
        text += "\n\n" + LOOK_HELP
    if module == "shaper":
        text += ("\n\nHow the SHAPER tools work (in this turn finish_turn ends it, "
                 "not finish_stage):\n\n" + spec_for("shaper").prompt(cadence))
    if meshed:
        text += "\n\n" + _smesh_howto()
    return text


def _spec(session: AmendSession) -> ModuleSpec:
    base = spec_for(session.module)
    smesh = spec_for("smesh")

    def tools_for(client):
        defs = dict(base.tools_for(client))
        session.tool_module = {n: session.module for n in defs}
        # The CAD module keeps a name both have (get_subshapes: SMESH's hands
        # CAD shapes to the CAD module's own). Core SMESH tools load as the
        # category "smesh", the rest by name.
        for n, d in smesh.tools_for(client).items():
            if n in defs:
                continue
            cat = "smesh" if n in smesh.core_tools else f"smesh_{d.get('category')}"
            defs[n] = {**d, "category": cat}
            session.tool_module[n] = "smesh"
        defs["edit_arg"] = EDIT_ARG_DEF
        defs["delete_node"] = DELETE_NODE_DEF
        defs["rename_object"] = RENAME_OBJECT_DEF
        if session.images:
            defs["reread_image"] = REREAD_IMAGE_DEF
        if session.view:
            defs["look_at_view"] = LOOK_AT_VIEW_DEF
        session.tool_category = {n: d.get("category") for n, d in defs.items()}
        return defs

    core = base.core_tools | (smesh.core_tools if session.meshed else frozenset())
    return ModuleSpec(
        name="amend",
        prompt=lambda cadence: _prompt(session.module, cadence, session.meshed,
                                       bool(session.images), session.view),
        terminator=Terminator(name=FINISH_TURN.name, schema=FINISH_TURN.schema,
                              description=FINISH_TURN.description, handle=session.finish),
        gate=session.gate,
        extra_terminators=(REPLAN,),
        execute=session.execute,
        render_result=session.render,
        tools_for=tools_for,
        load_note=session.load_note,
        no_tool_nudge=("You did not call a tool. If the change is done, or you cannot make "
                       "it, call finish_turn and say so in its summary; otherwise make the "
                       "call for the next step."),
        on_exhausted=lambda call_log, last_error: {"exhausted": True, "last_error": last_error},
        core_tools=core,
        categories=base.categories + ("smesh",),
        risky_categories=base.risky_categories,
        measure_tools=base.measure_tools,
    )


def run_amend(text: str, graph, llm, client, turn: int, policy: dict, *,
              history=(), selection=None, session=None, cancel=None,
              image_description=None, earlier_images=(), image_reread_of=None,
              study_context: str = ""):
    session = session or AmendSession(graph, client, turn)
    blocks = ["Build graph:\n" + graph.render()]
    snap = _snapshot(client, graph)
    if snap:
        blocks.append(snap)
    transcript = render_transcript(history)
    if transcript:
        blocks.append("Conversation so far:\n" + transcript)
    if selection:
        blocks.append("The user currently has these selected in the viewer:\n"
                      + "\n".join(json.dumps(s) for s in selection))
    for image_turn, description in earlier_images:
        blocks.append(f"The user attached reference image(s) on turn {image_turn}; the "
                      "image-analysis agent described them as:\n" + description)
    if image_description and image_reread_of:
        blocks.append(f"The user attached the reference image(s) of turn {image_reread_of} "
                      "again; the image-analysis agent read them again with the user's "
                      "corrections, and this reading replaces its earlier one:\n"
                      + image_description)
    elif image_description:
        blocks.append("The user attached reference image(s) to this message; the "
                      "image-analysis agent describes them as:\n" + image_description)
    if len(earlier_images) + bool(image_description) > 1:
        blocks.append("Images came on several turns: a later one may show the current "
                      "result rather than the target. The user's words say which one the "
                      "model should match.")
    elif earlier_images or image_reread_of:
        blocks.append("The model you are amending should match this description unless "
                      "the user says otherwise.")
    if study_context:
        blocks.append(study_context)
    blocks.append(f"The user says: {text}")
    tools = ["edit_arg", "delete_node", "rename_object"]
    tools += ["reread_image"] if session.images else []
    tools += ["look_at_view"] if session.view else []
    stage_plan = {"module": "amend", "intent": text, "tools": tools}
    outcome = ToolSpecialist(_spec(session)).run(
        stage_plan, llm, client, policy["tool_iteration_cap"], blocks=tuple(blocks),
        tool_selection=policy.get("tool_selection", "hints"),
        verify_cadence=policy.get("verify_cadence", "final"), cancel=cancel)
    return session, outcome
