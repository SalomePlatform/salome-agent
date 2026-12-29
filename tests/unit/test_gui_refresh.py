# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""refresh() repaints the trees: SALOME updates a renamed row's text without redrawing it."""
import importlib
import sys
import types

import pytest


class FakeTree:
    def __init__(self, visible=True):
        self.visible, self.repaints = visible, 0

    def isVisible(self):
        return self.visible

    def viewport(self):
        return types.SimpleNamespace(update=self._update)

    def _update(self):
        self.repaints += 1


@pytest.fixture
def gui(monkeypatch):
    """gui_backend imported on fake Qt/SALOME modules, with the calls and widgets it sees."""
    calls, widgets = [], []

    def module(name, **attrs):
        mod = types.ModuleType(name)
        vars(mod).update(attrs)
        monkeypatch.setitem(sys.modules, name, mod)
        return mod

    module("SalomePyQt", usePySide=lambda: False)
    qtcore = module("PyQt5.QtCore", QObject=object, pyqtSignal=lambda *a: None, Qt=object)
    qtwidgets = module("PyQt5.QtWidgets", QTreeView=FakeTree,
                       QApplication=types.SimpleNamespace(allWidgets=lambda: widgets))
    module("PyQt5", QtCore=qtcore, QtWidgets=qtwidgets)
    swig = types.SimpleNamespace(updateObjBrowser=lambda: calls.append("browser"),
                                 UpdateView=lambda: calls.append("view"))
    module("libSALOME_Swig", SALOMEGUI_Swig=lambda: swig)
    monkeypatch.delitem(sys.modules, "agent_server.gui_backend", raising=False)
    gb = importlib.import_module("agent_server.gui_backend")
    invoker = types.SimpleNamespace(run_on_main=lambda fn, timeout: fn())
    yield types.SimpleNamespace(backend=gb.GuiBackend(invoker, build_namespace=lambda gui: {}),
                                calls=calls, widgets=widgets, swig=swig)
    sys.modules.pop("agent_server.gui_backend", None)
    package = sys.modules.get("agent_server")
    if hasattr(package, "gui_backend"):
        del package.gui_backend


def test_refresh_repaints_every_visible_tree(gui):
    browser, shaper, hidden = FakeTree(), FakeTree(), FakeTree(visible=False)
    gui.widgets += [browser, object(), shaper, hidden]
    gui.backend.refresh("SHAPER")
    assert gui.calls == ["browser", "view"]
    assert (browser.repaints, shaper.repaints, hidden.repaints) == (1, 1, 0)


def test_refresh_repaints_the_trees_when_the_view_update_fails(gui):
    def boom():
        raise RuntimeError("no view")

    gui.swig.UpdateView = boom
    tree = FakeTree()
    gui.widgets.append(tree)
    gui.backend.refresh("GEOM")
    assert tree.repaints == 1
