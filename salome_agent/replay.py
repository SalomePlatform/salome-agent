# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
from salome_agent.build_graph import BuildGraph, _num


class ReplayFailed(RuntimeError):
    def __init__(self, node_id: str, error: str):
        super().__init__(f"rebuilding {node_id} failed: {error}")
        self.node_id = node_id
        self.error = error


class RollbackFailed(RuntimeError):
    def __init__(self, message: str, graph: BuildGraph):
        super().__init__(message)
        self.graph = graph


def _forget(client, names) -> None:
    names = list(dict.fromkeys(names))
    if not names:
        return
    r = client.forget(names)
    if not r.get("ok"):
        raise ReplayFailed("forget", r.get("error") or "forget failed")


def _vars(graph: BuildGraph, ids) -> list[str]:
    return [v for nid in ids if nid in graph.nodes for v in graph.nodes[nid].out_vars]


def _call(client, node, args: dict, **kw) -> dict:
    if node.module != "geom":
        kw["module"] = node.module
    return client.call_tool(node.tool, args, **kw)


def replay(client, graph: BuildGraph, ids) -> None:
    for nid in sorted(ids, key=_num):
        node = graph.nodes[nid]
        r = _call(client, node, node.tool_args, pin=node.out_vars)
        if not r.get("ok"):
            raise ReplayFailed(nid, r.get("error") or "unknown error")
        graph.set_records(nid, r.get("records") or [])


def _renames(graph: BuildGraph, ids) -> list[str]:
    return [nid for nid in sorted(ids, key=_num)
            if nid in graph.nodes and graph.nodes[nid].tool == "rename_object"]


def _is_foreign_rename(graph: BuildGraph, nid: str) -> bool:
    """Whether rename node `nid` renamed a pre-existing object, not a built one."""
    return (any(r.get("keep") for r in graph.nodes[nid].records)
            and not graph.receivers(nid))


def _renames_to_undo(graph: BuildGraph, ids, removed=()) -> list[str]:
    """The renames to take back before `ids` are rebuilt and `removed` dropped.

    A step names a pre-existing object as it was called when the step ran, so
    it can only run again in a study whose later renames are undone. Those of
    built objects count too: one may have taken the name an undo gives back.
    Without a rename of a pre-existing object there is nothing to undo."""
    if not ids and not any(_is_foreign_rename(graph, n) for n in _renames(graph, removed)):
        return []
    touched = [_num(nid) for nid in {*ids, *removed} if nid in graph.nodes]
    if not touched:
        return []
    later = _renames(graph, [n for n in graph.nodes if _num(n) >= min(touched)])
    return later if any(_is_foreign_rename(graph, n) for n in later) else []


def _name_before(graph: BuildGraph, nid: str) -> str:
    """The name the object had before rename node `nid`. A built object is
    renamed by its handle, so its name is the one its last rename gave."""
    node = graph.nodes[nid]
    name = node.tool_args["name"]
    if graph.owner(name) is not None:
        for other in _renames(graph, graph.nodes):
            if _num(other) >= _num(nid):
                break
            o = graph.nodes[other]
            if o.module == node.module and o.tool_args["name"] == name:
                name = o.tool_args["new_name"]
    return name


def _undo_renames(client, graph: BuildGraph, renames) -> None:
    """Take `renames` back, last first; if one fails, make the others again."""
    undone: list[str] = []
    for nid in sorted(renames, key=_num, reverse=True):
        node = graph.nodes[nid]
        args = {**node.tool_args, "name": node.tool_args["new_name"].strip(),
                "new_name": _name_before(graph, nid)}
        r = _call(client, node, args)
        if not r.get("ok"):
            replay(client, graph.copy(), undone)
            raise ReplayFailed(nid, r.get("error") or "could not undo the rename")
        undone.append(nid)


def _swap(client, graph: BuildGraph, new: BuildGraph, ids, removed=()) -> None:
    """Forget `graph`'s nodes `ids` and `removed`, then build `ids` from `new`;
    on failure put `graph`'s nodes back."""
    undo = _renames_to_undo(graph, ids, removed)
    old = sorted({*ids, *removed, *undo}, key=_num)
    run = sorted({*ids, *(n for n in undo if n in new.nodes)}, key=_num)
    _undo_renames(client, graph, undo)
    _forget(client, _vars(graph, old))
    try:
        replay(client, new, run)
    except ReplayFailed as e:
        restored = graph.copy()
        try:
            if undo:
                _undo_renames(client, new, _renames(
                    new, [n for n in run if _num(n) < _num(e.node_id)]))
            _forget(client, _vars(new, ids) + _vars(graph, old))
            replay(client, restored, old)
        except ReplayFailed as e2:
            raise RollbackFailed(f"could not restore after a failed edit: {e2}", new) from e2
        raise


def apply_edit(client, graph: BuildGraph, node_id: str, param: str, value):
    new = graph.copy()
    new.edit_arg(node_id, param, value)
    ids = new.rebuilt_by(node_id)
    _swap(client, graph, new, ids)
    return new, ids


def apply_delete(client, graph: BuildGraph, node_id: str):
    owners = {o for nid in graph.affected(node_id) for o in graph.receivers(nid)}
    new = graph.copy()
    removed = [n.id for n in new.delete(node_id)]
    ids = sorted({nid for o in owners if o in new.nodes for nid in new.affected(o)}, key=_num)
    _swap(client, graph, new, ids, removed)
    return new, removed


def sync(client, current: BuildGraph, target: BuildGraph) -> BuildGraph:
    cur, tgt = current.nodes, target.nodes
    changed = [nid for nid, n in tgt.items()
               if nid not in cur or cur[nid].tool_args != n.tool_args]
    rebuild: set[str] = set()
    for nid in changed:
        rebuild |= set(target.rebuilt_by(nid))
    dropped_only = [nid for nid in cur if nid not in tgt]
    for nid in dropped_only:
        for o in current.receivers(nid):
            if o in tgt:
                rebuild |= set(target.affected(o))
    undo = _renames_to_undo(current, rebuild, dropped_only)
    _undo_renames(client, current, undo)
    drop = dropped_only + [nid for nid in rebuild if nid in cur]
    _forget(client, _vars(current, drop))
    out = target.copy()
    replay(client, out, rebuild | {nid for nid in undo if nid in tgt})
    return out


def rebuild_all(client, graph: BuildGraph, extra_names=()) -> BuildGraph:
    _undo_renames(client, graph, _renames_to_undo(graph, list(graph.nodes)))
    _forget(client, sorted(set(graph.all_out_vars()) | set(extra_names)))
    out = graph.copy()
    replay(client, out, list(out.nodes))
    return out
