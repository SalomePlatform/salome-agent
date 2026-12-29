# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import os
import uuid
from dataclasses import dataclass

from salome_agent.build_graph import BuildGraph
from salome_agent.executor_client import SessionDied, SessionPoisoned
from salome_agent.replay import ReplayFailed, _forget, rebuild_all, sync
from salome_agent.runner import EventMapper, drive, initial_state, show_results
from salome_agent.logs import log


def _built(final: dict) -> str | None:
    """A planned turn's summary: what each of its stages said it built."""
    stages = final.get("stages") or {}
    built = [stages[k].get("built") for k in sorted(stages)
             if stages[k].get("status") == "ok" and stages[k].get("built")]
    return "; ".join(built) or None


def _stage_vars(final: dict, *graphs: BuildGraph) -> list[str]:
    """Names a turn's stages built that no graph accounts for: a stage's calls
    reach build_graph only in assemble, and only when the stage is ok (task 259)."""
    known = {v for g in graphs for v in g.all_out_vars()}
    stages = final.get("stages") or {}
    names = [v for idx in sorted(stages) for r in stages[idx].get("call_log") or []
             for v in r.get("out_vars") or []]
    return [v for v in dict.fromkeys(names) if v not in known]


@dataclass
class TurnResult:
    status: str
    message: str
    final_state: dict

    @property
    def warnings(self) -> list[str]:
        from salome_agent.nodes.report import stage_warnings
        return stage_warnings(self.final_state or {})


class Conversation:
    """Everything that outlives a turn: one executor connection (the caller
    owns it and closes it), one LLM client, the build graph, the turn history
    and one run dir."""

    def __init__(self, config: dict, client, run_id: str, *, batch: bool = False,
                 verbose: int = 0, request_timeout: float | None = None, llm=None):
        from salome_agent import cli

        self.config = config
        self.client = client
        self.run_id = run_id
        self.batch = batch
        work_dir = os.path.expanduser(config.get("work_dir") or ".")
        self.run_dir = os.path.abspath(os.path.join(work_dir, run_id))
        trace = os.path.join(self.run_dir, "llm_trace.jsonl") if verbose >= 2 else None
        self.llm = llm or cli.build_llm(config, request_timeout, trace, run_id)
        self.graph = BuildGraph()
        self.turn_idx = 0
        self.history: list[dict] = []
        self.degraded = False
        self.ended = False
        self._snapshots: list[tuple] = []
        # what /undo took back, newest last: (graph, turn_idx, history)
        self._redo: list[tuple] = []
        self._stray: set[str] = set()
        # turn index -> {"request", "images"}: kept for reread_image and look_at_view,
        # outside the graph state so the base64 is not carried through every step
        self._images: dict[int, dict] = {}

    def _event(self, on_event, kind, **data):
        on_event({"kind": kind, "run_id": self.run_id, "data": data})

    def _write_outputs(self) -> None:
        import json

        from salome_agent.nodes.assembler import render_script

        os.makedirs(self.run_dir, exist_ok=True)
        with open(os.path.join(self.run_dir, "result.py"), "w") as f:
            f.write(render_script(self.graph, self.run_id))
        with open(os.path.join(self.run_dir, "build_graph.json"), "w") as f:
            json.dump(self.graph.to_dict(), f, indent=1)

    def turn(self, text: str, *, selection=None, images: list[str] | None = None, on_event,
             on_gate, cancel=None) -> TurnResult:
        """`images`: reference images for this turn as data: URIs (see
        cli.load_reference_image); the vision agent describes them first."""
        if self.ended:
            return TurnResult("ended", "the SALOME session is gone; start a new conversation", {})
        if self.degraded:
            return TurnResult("degraded", "the study no longer matches the model; run /rebuild", {})
        from salome_agent.graph import build_graph

        n = self.turn_idx
        self._event(on_event, "turn_start", turn=n, text=text)
        before = self.graph.copy()
        inp = initial_state(text, self.config, self.client, self.run_id, self.batch,
                            reference_images=list(images) if images else None)
        inp.update(build_graph=self.graph.to_dict(), turn_idx=n, selection=selection,
                   history=list(self.history))
        if images:
            self._images[n] = {"request": text, "images": list(images)}
        else:
            self._images.pop(n, None)
        cfg = {"configurable": {"thread_id": uuid.uuid4().hex, "llm_client": self.llm,
                                "executor_client": self.client,
                                "turn_images": dict(self._images)}}
        shown: list[str] = []

        def on_stage_event(ev: dict) -> None:
            on_event(ev)
            names = (ev.get("data") or {}).get("names") if ev.get("kind") == "stage_done" else None
            if names:
                shown.extend(names)
                self._viewer("display", names)

        # From the tool's own result, whichever path ran it (a stage, a chat edit,
        # a replay): the model's summary may claim a file that was never written.
        if self.client is not None:
            self.client.on_file = lambda path: self._event(on_event, "file_written", path=path)
        try:
            final = drive(build_graph(batch=self.batch), inp, cfg,
                          EventMapper(self.run_id, self.run_dir), self.llm, on_stage_event,
                          on_gate, cancel)
        finally:
            if self.client is not None:
                self.client.on_file = None
        result = self._settle(final, before)
        if not self.ended:
            results = set(self.graph.result_names())
            consumed = [n for n in shown if n not in results]
            if consumed:
                self._viewer("hide", consumed)
            show_results(self.client, self.graph.to_dict())
        outcome = final.get("turn_outcome") or {}
        if result.status in ("ok", "needs_input"):
            if images and final.get("image_spec"):
                reread_of = final.get("image_reread_of")
                self.history.append({"event": "image",
                                     "turn": n if reread_of is None else reread_of,
                                     "spec": final["image_spec"], "at": n})
            for t, spec in outcome.get("image_rereads") or ():
                self.history.append({"event": "image", "turn": t, "spec": spec, "at": n})
        warnings = result.warnings
        self.history.append({"event": "turn", "turn": n, "text": text,
                             "status": result.status,
                             "summary": outcome.get("summary") or _built(final),
                             **({"warnings": warnings} if warnings else {})})
        usage = getattr(self.llm, "usage", None)
        self._event(on_event, "turn_done", turn=n, status=result.status, message=result.message,
                    usage=dict(usage) if usage else None, warnings=warnings)
        return result

    def _viewer(self, action: str, names: list) -> None:
        """Best-effort: a viewer problem must never fail a turn."""
        if self.client is None:
            return
        try:
            getattr(self.client, action)(names)
        except Exception as e:  # noqa: BLE001
            log.warning("could not %s %s in the viewer: %s", action, names, e)

    def _settle(self, final: dict, before: BuildGraph) -> TurnResult:
        after = BuildGraph.from_dict(final.get("build_graph")) if final.get("build_graph") else before
        fatal = final.get("fatal") or ""
        outcome = final.get("turn_outcome") or {}
        if final.get("degraded"):
            self.degraded = True
            self._stray |= set(after.all_out_vars()) | set(_stage_vars(final, before, after))
            self.graph = before
            return TurnResult("degraded", f"{fatal} — run /rebuild", final)
        if "SALOME agent server" in fatal:
            self.ended = True
            return TurnResult("ended", fatal, final)
        if fatal or final.get("aborted") or outcome.get("exhausted"):
            stage_error = (outcome.get("last_error") or {}).get("message")
            message = fatal or ("turn cancelled" if final.get("aborted") else
                                stage_error if str(stage_error or "").startswith("stage ended:")
                                else "ran out of tool iterations")
            return self._rollback(after, before, message, final)
        self._snapshots.append((before, self.turn_idx, len(self.history)))
        self._redo.clear()
        self.graph = after
        self.turn_idx += 1
        if outcome.get("question"):
            return TurnResult("needs_input", outcome["question"], final)
        return TurnResult("ok", outcome.get("summary") or _built(final) or "done", final)

    def _rollback(self, after, before, message, final) -> TurnResult:
        stray = _stage_vars(final, before, after)
        try:
            self.graph = sync(self.client, current=after, target=before)
            _forget(self.client, stray)
        except (SessionDied, SessionPoisoned) as e:
            self.ended = True
            return TurnResult("ended", f"{message}; session lost during rollback: {e}", final)
        except ReplayFailed as e:
            self.degraded = True
            self._stray |= set(after.all_out_vars()) | set(stray)
            self.graph = before
            return TurnResult("degraded", f"{message}; rollback failed: {e} — run /rebuild", final)
        self._write_outputs()
        return TurnResult("failed", message, final)

    def undo(self) -> TurnResult:
        if self.ended or self.degraded:
            return self.turn("", on_event=lambda e: None, on_gate=None)
        if not self._snapshots:
            return TurnResult("failed", "nothing to undo", {})
        target, turn_idx, hist_len = self._snapshots.pop()
        undone = (self.graph, self.turn_idx, list(self.history))
        try:
            self.graph = sync(self.client, current=self.graph, target=target)
        except ReplayFailed as e:
            self.degraded = True
            self.graph = target
            return TurnResult("degraded", f"undo failed: {e} — run /rebuild", {})
        self._redo.append(undone)
        self.turn_idx = turn_idx
        self.history = self.history[:hist_len]
        self._write_outputs()
        show_results(self.client, self.graph.to_dict())
        return TurnResult("ok", f"undone back to turn {turn_idx}", {})

    def redo(self) -> TurnResult:
        if self.ended or self.degraded:
            return self.turn("", on_event=lambda e: None, on_gate=None)
        if not self._redo:
            return TurnResult("failed", "nothing to redo", {})
        target, turn_idx, history = self._redo.pop()
        snapshot = (self.graph, self.turn_idx, len(self.history))
        try:
            self.graph = sync(self.client, current=self.graph, target=target)
        except ReplayFailed as e:
            self.degraded = True
            self.graph = target
            return TurnResult("degraded", f"redo failed: {e} — run /rebuild", {})
        self._snapshots.append(snapshot)
        self.turn_idx = turn_idx
        self.history = history
        self._write_outputs()
        show_results(self.client, self.graph.to_dict())
        return TurnResult("ok", f"redone up to turn {turn_idx}", {})

    def rebuild(self) -> TurnResult:
        if self.ended:
            return TurnResult("ended", "the SALOME session is gone", {})
        try:
            self.graph = rebuild_all(self.client, self.graph, extra_names=sorted(self._stray))
        except ReplayFailed as e:
            return TurnResult("degraded", f"rebuild failed: {e}", {})
        self.degraded = False
        self._stray.clear()
        self._write_outputs()
        show_results(self.client, self.graph.to_dict())
        return TurnResult("ok", f"rebuilt {len(self.graph.nodes)} node(s)", {})
