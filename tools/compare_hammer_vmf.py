#!/usr/bin/env python3
"""Compare a Hammer++-saved VMF with its source by meaningful structure."""

from __future__ import annotations

import argparse
from collections import Counter
from decimal import Decimal
from pathlib import Path
import re
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from source.vmf_import import RawVMFBlock, RawVMFDocument, parse_vmf_text


_SEPARATE_BLOCKS = {"solid", "dispinfo", "editor", "visgroup", "cameras", "cordons", "viewsettings", "hidden"}
_NUMERIC_FIELDS = {
    "plane", "uaxis", "vaxis", "rotation", "startposition", "power", "elevation",
    "lightmapscale", "smoothing_groups", "subdiv", "flags",
}
_DISPLACEMENT_ARRAYS = {
    "normals", "distances", "offsets", "offset_normals", "alphas", "triangle_tags", "allowed_verts",
}
_NUMERIC_TOKEN = re.compile(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
_VALUE_TOKEN = re.compile(r"[^\s()\[\]]+|[()\[\]]")
_CATEGORIES = ("Solids", "Displacements", "Entities / references", "Visgroups")


def _numeric_value(value: str) -> tuple[Decimal | str, ...]:
    return tuple(Decimal(token) if _NUMERIC_TOKEN.fullmatch(token) else token for token in _VALUE_TOKEN.findall(value))


def _signature(block: RawVMFBlock) -> tuple:
    """Ignore distinct-key order while retaining the order of repeated keys."""
    name = block.name.casefold()
    properties: dict[str, list] = {}
    for prop in block.properties:
        key = prop.key.casefold()
        value = _numeric_value(prop.value) if key in _NUMERIC_FIELDS or name in _DISPLACEMENT_ARRAYS else prop.value
        properties.setdefault(key, []).append(value)
    children = Counter(
        _signature(child) for child in block.blocks if child.name.casefold() not in _SEPARATE_BLOCKS
    )
    return name, tuple((key, tuple(properties[key])) for key in sorted(properties)), frozenset(children.items())


def _property(block: RawVMFBlock, key: str) -> str:
    return next((prop.value for prop in block.properties if prop.key.casefold() == key), "?")


def _semantic_items(doc: RawVMFDocument) -> dict[str, dict[str, Counter]]:
    items: dict[str, dict[str, Counter]] = {category: {} for category in _CATEGORIES}

    def add(category: str, label: str, value: tuple) -> None:
        items[category].setdefault(label, Counter())[value] += 1

    def visit(block: RawVMFBlock, owner: str) -> None:
        name = block.name.casefold()
        if name in {"world", "entity", "solid", "side", "visgroup"}:
            id_key = "visgroupid" if name == "visgroup" else "id"
            label = f"{name} id={_property(block, id_key)}"
            if name == "entity":
                add("Entities / references", label, _signature(block))
            elif name == "solid":
                add("Solids", f"{label} in {owner}", _signature(block))
            elif name == "visgroup":
                add("Visgroups", f"{label} in {owner}", _signature(block))
            owner = label
        elif name == "dispinfo":
            add("Displacements", owner, _signature(block))
            return
        elif name == "editor":
            memberships = tuple(sorted(prop.value for prop in block.properties if prop.key.casefold() == "visgroupid"))
            if memberships:
                add("Visgroups", f"membership of {owner}", memberships)
            return
        elif name not in {"visgroups", "hidden"}:
            return
        for child in block.blocks:
            visit(child, owner)

    for block in doc.blocks:
        visit(block, "map")
    return items


def _read_items(path: Path) -> dict[str, dict[str, Counter]]:
    try:
        return _semantic_items(parse_vmf_text(path.read_text(encoding="utf-8-sig")))
    except (OSError, ValueError, ArithmeticError) as error:
        raise ValueError(f"{path}: {error}") from error


def compare_texts(before: str, after: str) -> tuple[bool, list[str]]:
    return _compare_items(_semantic_items(parse_vmf_text(before)), _semantic_items(parse_vmf_text(after)))


def _compare_items(before: dict[str, dict[str, Counter]], after: dict[str, dict[str, Counter]]) -> tuple[bool, list[str]]:
    report: list[str] = []
    for category in _CATEGORIES:
        left, right = before[category], after[category]
        if left == right:
            continue
        report.append(f"{category}:")
        for label in sorted(left.keys() | right.keys()):
            if label not in left:
                report.append(f"  added {label}")
            elif label not in right:
                report.append(f"  removed {label}")
            elif left[label] != right[label]:
                report.append(f"  changed {label}")
    if report:
        return True, report
    return False, ["No structural changes: solids, displacements, entities/references, and visgroups match."]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog="Exit codes: 0 match, 1 changes, 2 unreadable or invalid VMF.")
    parser.add_argument("original", type=Path, help="VMF before opening/saving in Hammer++")
    parser.add_argument("saved", type=Path, help="VMF saved by Hammer++")
    args = parser.parse_args(argv)
    try:
        changed, report = _compare_items(_read_items(args.original), _read_items(args.saved))
    except ValueError as exc:
        print(f"Cannot compare VMFs: {exc}", file=sys.stderr)
        return 2
    print(f"Original: {args.original}\nSaved:    {args.saved}")
    print("\n".join(report))
    return 1 if changed else 0


if __name__ == "__main__":
    raise SystemExit(main())
