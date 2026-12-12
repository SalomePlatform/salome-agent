# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import threading
import traceback as tb_module
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from typing import Protocol

from executor import geom


def _run_with_timeout(code: str, namespace: dict, timeout: float) -> dict:
    # Moved verbatim from executor/executor.py. The watchdog thread is a
    # best-effort bound only — a C-level Compute() may not respond. In the
    # persistent-server world a timeout must also poison the backend
    # (HeadlessBackend.run_code below) since the abandoned thread keeps
    # mutating `namespace`.
    out, err = StringIO(), StringIO()
    result = {"ok": False, "stdout": "", "stderr": "", "exception": None,
              "traceback": None, "offending_line": None}

    def target():
        try:
            with redirect_stdout(out), redirect_stderr(err):
                exec(compile(code, "<stage>", "exec"), namespace)
            result["ok"] = True
        except SyntaxError as e:
            result["exception"] = str(e)
            result["offending_line"] = e.lineno
        except BaseException as e:  # noqa: BLE001
            result["exception"] = str(e)
            result["traceback"] = "".join(tb_module.format_exc())
            for entry in tb_module.extract_tb(e.__traceback__):
                if entry.filename == "<stage>":
                    result["offending_line"] = entry.lineno

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        result["exception"] = f"timeout after {timeout}s"
    result["stdout"] = out.getvalue()
    result["stderr"] = err.getvalue()
    return result


# Where an agent-built object shows in the study tree and the viewer.
_SHAPE_COMPONENTS = ("GEOM", "SHAPERSTUDY")


def _find(study, name, components=_SHAPE_COMPONENTS):
    return [sobj for comp in components for sobj in study.FindObjectByName(name, comp)]


def _is_owned(name: str, owned, name_prefix: str) -> bool:
    if owned is None:
        return True
    return name in owned or bool(name_prefix and name.startswith(name_prefix))


def forget_names(namespace: dict, geom_bindings: dict, names: list, erase=None,
                 *, owned=None, name_prefix: str = "") -> dict:
    """erase(entry), when given, takes the object out of the viewer first —
    removing the study object alone leaves its presentation on screen."""
    study = namespace["salome"].myStudy
    builder = study.NewBuilder()
    removed = []
    for name in names:
        if not _is_owned(name, owned, name_prefix):
            continue
        geom_bindings.pop(name, None)
        for sobj in _find(study, name):
            if erase is not None:
                try:
                    erase(sobj.GetID())
                except Exception:
                    pass
            builder.RemoveObjectWithChildren(sobj)
            if name not in removed:
                removed.append(name)
    return {"ok": True, "removed": removed}


def display_names(namespace: dict, names: list, show,
                  *, owned=None, name_prefix: str = "") -> dict:
    study = namespace["salome"].myStudy
    shown = []
    for name in names:
        if not _is_owned(name, owned, name_prefix):
            continue
        for sobj in _find(study, name, ("GEOM",)):
            show(sobj.GetID())
            shown.append(name)
    return {"ok": True, "shown": shown}


def hide_names(namespace: dict, names: list, erase,
               *, owned=None, name_prefix: str = "") -> dict:
    """Takes objects out of the viewer; they stay in the study."""
    study = namespace["salome"].myStudy
    hidden = []
    for name in names:
        if not _is_owned(name, owned, name_prefix):
            continue
        for sobj in _find(study, name, ("GEOM",)):
            erase(sobj.GetID())
            hidden.append(name)
    return {"ok": True, "hidden": hidden}


_AGENT_COMPONENTS = ("GEOM", "SMESH", "SHAPERSTUDY")


def study_objects(namespace: dict) -> list:
    study = namespace["salome"].myStudy
    out = []
    for comp_name in _AGENT_COMPONENTS:
        comp = study.FindComponent(comp_name)
        if comp is None:
            continue
        it = study.NewChildIterator(comp)
        while it.More():
            sobj = it.Value()
            # a removed object leaves its label behind, emptied of attributes
            if sobj.GetAllAttributes():
                out.append(sobj)
            it.Next()
    return out


def clear_study(namespace: dict) -> int:
    objs = study_objects(namespace)
    builder = namespace["salome"].myStudy.NewBuilder()
    for sobj in objs:
        builder.RemoveObjectWithChildren(sobj)
    return len(objs)


def _owned_names(backend) -> set[str]:
    names = set(getattr(backend, "geom_bindings", {}) or ())
    sh = backend.__dict__.get("shaper_state") if hasattr(backend, "__dict__") else None
    if sh is not None:
        sh_foreign = getattr(sh, "foreign", set()) or set()
        names.update(k for k in (getattr(sh, "objects", {}) or ()) if k not in sh_foreign)
        names.update(getattr(sh, "sketches", {}) or ())
        names.update(k for k in (getattr(sh, "groups", {}) or ()) if k not in sh_foreign)
    sm = backend.__dict__.get("smesh_state") if hasattr(backend, "__dict__") else None
    if sm is not None:
        names.update(k for k, v in (getattr(sm, "meshes", {}) or {}).items()
                     if not getattr(v, "foreign", False))
        names.update(k for k, v in (getattr(sm, "geo_groups", {}) or {}).items()
                     if getattr(v, "owner", "") not in ("geom_study", "shaper_study"))
    return names


def _object_kind(comp: str, obj, geompy, parent: str | None) -> str:
    if obj is None:
        return ""
    tname = type(obj).__name__
    if comp == "GEOM":
        group_code = (getattr(geompy, "ShapeType", None) or {}).get("GROUP")
        try:
            if group_code is not None and hasattr(obj, "GetType") and obj.GetType() == group_code:
                return "group"
        except Exception:
            pass
        if hasattr(obj, "GetShapeType"):
            try:
                return str(obj.GetShapeType()).lower()
            except Exception:
                pass
        return "group" if parent else "shape"
    if comp == "SHAPERSTUDY":
        return "group" if tname == "_objref_SHAPER_Group" else "shape"
    if comp == "SMESH":
        if parent is None:
            return "mesh"
        if "submesh" in tname.lower():
            return "submesh"
        return "mesh_group"
    return ""


def _safe_visible(is_visible, entry: str):
    if is_visible is None:
        return None
    try:
        return bool(is_visible(entry))
    except Exception:
        return False


def evict_stale_geom(backend) -> None:
    """Drop cached GEOM bindings whose CORBA objects no longer exist."""
    bindings = getattr(backend, "geom_bindings", None)
    if not isinstance(bindings, dict):
        return
    for name, obj in list(bindings.items()):
        if hasattr(obj, "_non_existent"):
            try:
                dead = bool(obj._non_existent())
            except Exception:
                dead = True
            if dead:
                bindings.pop(name, None)


def evict_stale(backend) -> None:
    """Drop dead handles across GEOM, SHAPER, and SMESH caches (e.g. after
    File -> New study in the SALOME GUI)."""
    evict_stale_geom(backend)
    from executor.shaper.state import evict_stale as evict_shaper
    from executor.smesh.state import evict_stale as evict_smesh
    evict_shaper(backend)
    evict_smesh(backend)


def _shaper_result_kind(feat, res) -> str:
    kind = feat.getKind() if hasattr(feat, "getKind") else ""
    if kind == "Point":
        return "point"
    if kind == "Axis":
        return "axis"
    if kind == "Plane":
        return "plane"
    if kind == "Group":
        return "group"
    try:
        shp = res.shape()
        if shp is not None and hasattr(shp, "shapeTypeStr"):
            return str(shp.shapeTypeStr()).lower()
    except Exception:
        pass
    return "shape"


def _shaper_session_inventory(owned, prefix: str, seen_names: set[str]) -> list[dict]:
    """Walk SHAPER's live ModelAPI_Session Parts so hand-built SHAPER objects
    are discovered even before publishing to SHAPERSTUDY."""
    try:
        import ModelAPI
        sess = ModelAPI.ModelAPI_Session.get()
        if not sess.hasModuleDocument():
            return []
        part_set = sess.moduleDocument()
        feats = list(part_set.allFeatures())
    except Exception:
        return []
    out: list[dict] = []
    for pf in feats:
        try:
            if pf.getKind() != "Part":
                continue
            first = pf.firstResult()
            if first is None:
                continue
            rp = ModelAPI.modelAPI_ResultPart(first)
            if rp is None or not rp.isActivated():
                continue
            pdoc = rp.partDoc()
            if pdoc is None:
                continue
            part_name = rp.data().name() if rp.data() is not None else ""
            for feat in pdoc.allFeatures():
                if feat.getKind() == "Sketch":
                    continue
                for res in feat.results():
                    if res is None or res.shape() is None:
                        continue
                    if hasattr(res, "isConcealed") and res.isConcealed():
                        continue
                    rname = res.data().name() if res.data() is not None else ""
                    if not rname or rname in seen_names:
                        continue
                    seen_names.add(rname)
                    vis = bool(res.isDisplayed()) if hasattr(res, "isDisplayed") else None
                    out.append({
                        "name": rname,
                        "component": "SHAPER",
                        "entry": "",
                        "kind": _shaper_result_kind(feat, res),
                        "parent": part_name or None,
                        "visible": vis,
                        "owned": _is_owned(rname, owned, prefix),
                    })
        except Exception:
            continue
    return out


def list_study_inventory(backend, is_visible=None) -> list[dict]:
    """Walk GEOM, SHAPERSTUDY, SMESH, and live SHAPER Parts in the study
    (including child groups and sub-meshes), skipping emptied labels."""
    evict_stale(backend)
    study = backend.namespace["salome"].myStudy
    geompy = backend.namespace.get("geompy")
    owned = _owned_names(backend)
    prefix = getattr(backend, "name_prefix", "") or ""
    out: list[dict] = []

    def walk_children(comp: str, parent_sobj, top_name: str):
        it = study.NewChildIterator(parent_sobj)
        while it.More():
            ch = it.Value()
            it.Next()
            if not ch.GetAllAttributes():
                continue
            obj = ch.GetObject()
            name = ch.GetName()
            if obj is not None and name:
                entry = ch.GetID()
                out.append({
                    "name": name,
                    "component": comp,
                    "entry": entry,
                    "kind": _object_kind(comp, obj, geompy, top_name),
                    "parent": top_name,
                    "visible": _safe_visible(is_visible, entry),
                    "owned": _is_owned(name, owned, prefix),
                })
            walk_children(comp, ch, top_name)

    for comp in ("GEOM", "SHAPERSTUDY", "SMESH"):
        root = study.FindComponent(comp)
        if root is None:
            continue
        it = study.NewChildIterator(root)
        while it.More():
            sobj = it.Value()
            it.Next()
            if not sobj.GetAllAttributes():
                continue
            name = sobj.GetName()
            obj = sobj.GetObject()
            if obj is not None and name:
                entry = sobj.GetID()
                out.append({
                    "name": name,
                    "component": comp,
                    "entry": entry,
                    "kind": _object_kind(comp, obj, geompy, None),
                    "parent": None,
                    "visible": _safe_visible(is_visible, entry),
                    "owned": _is_owned(name, owned, prefix),
                })
                walk_children(comp, sobj, name)
    seen_shaper = {o["name"] for o in out if o["component"] == "SHAPERSTUDY"}
    out.extend(_shaper_session_inventory(owned, prefix, seen_shaper))
    return out


def resolve_study_object(backend, name: str, components: tuple[str, ...],
                         is_visible=None) -> tuple:
    """Resolve `name` across `components` (in order). Disambiguates duplicates
    when exactly one match is visible; raises ValueError if still ambiguous or
    LookupError if absent."""
    study = backend.namespace["salome"].myStudy
    matches: list[tuple] = []
    for comp in components:
        for sobj in study.FindObjectByName(name, comp):
            if hasattr(sobj, "GetAllAttributes") and not sobj.GetAllAttributes():
                continue
            matches.append((sobj, comp))
    if not matches:
        raise LookupError(f"no study object named {name!r} in {', '.join(components)}")
    if len(matches) == 1:
        return matches[0]
    vis_fn = is_visible if is_visible is not None else getattr(backend, "_is_visible_fn", None)
    if vis_fn is not None:
        vis = [m for m in matches if _safe_visible(vis_fn, m[0].GetID())]
        if len(vis) == 1:
            return vis[0]
    desc = ", ".join(f"{c} ({s.GetID()})" for s, c in matches)
    raise ValueError(f"multiple study objects named {name!r}: {desc} — hide the others or rename")


class Backend(Protocol):
    name_prefix: str
    namespace: dict
    geom_bindings: dict

    def begin_session(self, run_id: str | None) -> None: ...
    def end_session(self) -> None: ...
    def run_code(self, code: str, timeout: float, module: str | None = None) -> dict: ...
    def refresh(self, module: str | None) -> None: ...
    def run_tool(self, fn, timeout: float): ...
    def forget(self, names: list) -> dict: ...
    def display(self, names: list) -> dict: ...
    def hide(self, names: list) -> dict: ...
    def view_image(self) -> dict: ...
    def find_object(self, name: str): ...
    def leftovers(self) -> int: ...
    def list_study(self) -> list[dict]: ...
    def clear_study(self) -> dict: ...
    def poisoned(self) -> bool: ...


class HeadlessBackend:
    mode = "headless"

    def __init__(self, build_namespace=None):
        if build_namespace is None:
            from agent_server.namespace import build_namespace as bn
            build_namespace = bn
        self._build = build_namespace
        self.name_prefix = ""
        self.namespace = self._build(False)
        self.geom_bindings: dict = {}
        self._poisoned = False

    def begin_session(self, run_id: str | None) -> None:
        # The study outlives the run on a --serve-forever server, so name by
        # run as GuiBackend does: forget-by-name must not reach another run's objects.
        self.name_prefix = f"sa_{run_id}_" if run_id else ""
        geom.reset_counters()
        self.geom_bindings.clear()

    def end_session(self) -> None:
        pass

    def run_code(self, code: str, timeout: float, module: str | None = None) -> dict:
        r = _run_with_timeout(code, self.namespace, timeout)
        if not r["ok"] and (r["exception"] or "").startswith("timeout after"):
            self._poisoned = True
        return r

    def refresh(self, module: str | None) -> None:
        pass

    def run_tool(self, fn, timeout: float):
        return fn()

    def forget(self, names: list) -> dict:
        return forget_names(self.namespace, self.geom_bindings, names,
                            owned=_owned_names(self), name_prefix=self.name_prefix)

    def display(self, names: list) -> dict:
        return {"ok": True, "shown": []}

    def hide(self, names: list) -> dict:
        return {"ok": True, "hidden": []}

    def view_image(self) -> dict:
        return {"ok": False, "error": "this SALOME session is headless: it has no viewer"}

    def find_object(self, name: str):
        fo = self.namespace["find_object"]
        try:
            return fo(self.name_prefix + name)
        except LookupError:
            return fo(name)

    def leftovers(self) -> int:
        return len(study_objects(self.namespace))

    def list_study(self) -> list[dict]:
        return list_study_inventory(self)

    def clear_study(self) -> dict:
        return {"ok": True, "removed": clear_study(self.namespace)}

    def poisoned(self) -> bool:
        return self._poisoned
