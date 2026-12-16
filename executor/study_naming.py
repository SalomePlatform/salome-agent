# Copyright (C) 2026  salome-agent authors
# LGPL 2.1 or later
"""Shared validation and SALOMEDS rename helpers (leaf module, no server imports)."""


def validate_study_name(name) -> str:
    """Validate and normalise a name for the SALOME Object Browser and SHAPER tree."""
    if not isinstance(name, str):
        raise ValueError(f"new_name must be a string, got {name!r}")
    cleaned = name.strip()
    if not cleaned:
        raise ValueError("new_name must not be empty")
    if any(ord(c) < 32 or ord(c) == 127 for c in cleaned):
        raise ValueError(f"new_name {name!r} must not contain control characters")
    if "/" in cleaned:
        raise ValueError(f"new_name {name!r} must not contain '/'")
    return cleaned


def set_sobject_name(study, sobj, new_name: str) -> None:
    """Rename a SALOMEDS SObject in the study tree."""
    builder = study.NewBuilder()
    if hasattr(builder, "SetName"):
        builder.SetName(sobj, new_name)
    else:
        attr = builder.FindOrCreateAttribute(sobj, "AttributeName")
        attr.SetValue(new_name)
