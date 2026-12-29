# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
import os
import sys

# salome_init()'s import chain mutates sys.path (KERNEL's extend_path), which
# would drop a later sys.path.insert — put the repo root on the path here, at
# module load, before anything salome_init-adjacent runs.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _find_object_factory(salome_kernel):
    def find_object(name: str, component: str | None = None):
        def walk(sobj):
            it = salome_kernel.myStudy.NewChildIterator(sobj)
            while it.More():
                child = it.Value()
                if child.GetName() == name:
                    return child.GetObject()
                found = walk(child)
                if found is not None:
                    return found
                it.Next()
            return None
        root = (salome_kernel.myStudy.FindComponent(component) if component
                else salome_kernel.myStudy.FindObjectID("0:1"))
        result = walk(root) if root is not None else None
        if result is None:
            where = f" in {component}" if component else ""
            raise LookupError(f"no study object named {name!r}{where}")
        return result
    return find_object


def build_namespace(live: bool) -> dict:
    if not live:
        import KernelBasis
        KernelBasis.setSSLMode(True)
    import salome
    import SALOMEDS
    salome.salome_init()   # guarded — no-op if the GUI already ran it (live=True)
    from salome.geom import geomBuilder
    geompy = geomBuilder.New()
    from salome.smesh import smeshBuilder
    smesh = smeshBuilder.New()
    return {
        "salome": salome, "geompy": geompy, "smesh": smesh,
        "SALOMEDS": SALOMEDS,
        "study_ns": "salome_agent_run",
        "find_object": _find_object_factory(salome),
    }
