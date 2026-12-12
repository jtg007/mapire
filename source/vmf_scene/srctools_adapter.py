"""Dedicated adapter isolating ``srctools.vmf`` displacement and visgroup contracts.

Centralizes all interactions with ``srctools`` displacement vertices and worldspawn-solid
visgroup serialization so neither ``exporter.py`` nor ``loader.py`` touches private
``srctools`` attributes (such as ``Side._disp_verts``) or fragile line-based text hacks:
- Displacement vertices are accessed exclusively via the public ``Side.is_disp``,
  ``Side.disp_size``, and ``Side[x, y]`` indexing contract, raising
  :class:`SrctoolsContractError` with a clear diagnostic if an upstream ``srctools``
  change violates that contract.
- Worldspawn solid ``visgroupid`` metadata (omitted by ``srctools``'s
  ``Entity.export(_is_worldspawn=True)``) is attached via a structured VMF block-span
  AST pass that works regardless of key order, missing ``"color"`` keys, omitted
  ``editor`` blocks, or ``hidden`` wrappers, and stays idempotent if a future
  ``srctools`` release emits ``visgroupid`` natively.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
from typing import Iterable, Iterator, Mapping

from srctools import Keyvalues, VMF, Vec
from srctools.vmf import DispVertex, Side, Solid

from core.native_backend import get_native_submodule

from ._locale import c_numeric_locale


class SrctoolsContractError(RuntimeError):
    """Raised when ``srctools`` violates an expected public VMF/displacement contract."""


def find_or_create_visgroup(vmf: VMF, name: str, color_rgb: tuple[int, int, int]):
    """Return an existing top-level visgroup matching *name* (case-insensitive) or create it."""

    for vg in vmf.vis_tree:
        if vg.name.lower() == name.lower():
            return vg
    return vmf.create_visgroup(name, color=Vec(color_rgb[0], color_rgb[1], color_rgb[2]))


def iter_vmf_solids(vmf: VMF) -> Iterator[Solid]:
    """Yield every worldspawn brush and brush-entity solid in deterministic order."""

    yield from vmf.brushes
    for ent in vmf.entities:
        yield from ent.solids


def get_displacement_vertices(side: Side) -> tuple[DispVertex, ...] | None:
    """Return row-major displacement vertices via public ``Side[x, y]`` indexing, or ``None`` if non-disp."""

    if not getattr(side, "is_disp", False):
        return None
    try:
        size = int(getattr(side, "disp_size", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise SrctoolsContractError(f"Invalid srctools Side.disp_size: {exc}") from exc
    if size < 3:
        return None
    try:
        verts = tuple(side[x, y] for y in range(size) for x in range(size))
    except (ValueError, IndexError, TypeError, AttributeError) as exc:
        raise SrctoolsContractError(
            f"srctools Side[x, y] displacement contract failed (size={size}): {exc}"
        ) from exc
    if len(verts) != size * size:
        raise SrctoolsContractError(
            f"Expected {size * size} displacement vertices from Side[x, y], got {len(verts)}"
        )
    sample = verts[0]
    for required_attr in ("normal", "distance", "offset", "alpha"):
        if not hasattr(sample, required_attr):
            raise SrctoolsContractError(
                f"srctools DispVertex is missing required attribute {required_attr!r}"
            )
    return verts


def index_displacement_sides(vmf: VMF) -> dict[int, Side]:
    """Index all valid displacement ``Side`` instances in *vmf* by integer Hammer side ID."""

    disp_sides_by_id: dict[int, Side] = {}
    for solid in iter_vmf_solids(vmf):
        for side in solid.sides:
            if not getattr(side, "is_disp", False):
                continue
            verts = get_displacement_vertices(side)
            if not verts:
                continue
            try:
                disp_sides_by_id[int(side.id)] = side
            except (TypeError, ValueError):
                continue
    return disp_sides_by_id


def apply_displacement_deltas_to_side(
    side: Side,
    *,
    dz_by_index: Mapping[str, object] | None = None,
    d_alpha_by_index: Mapping[str, object] | None = None,
) -> bool:
    """Apply Z and blend-alpha deltas to *side* through the public ``Side[x, y]`` adapter."""

    verts_list = get_displacement_vertices(side)
    if not verts_list:
        return False
    vcnt = len(verts_list)
    side_modified = False

    if isinstance(dz_by_index, Mapping):
        for k_str in sorted(dz_by_index.keys(), key=lambda s: int(s)):
            try:
                li = int(k_str)
                dz = float(dz_by_index[k_str])  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if 0 <= li < vcnt and abs(dz) >= 1e-6:
                dv = verts_list[li]
                vec = dv.normal * float(dv.distance) + Vec(0.0, 0.0, dz)
                mag = float(vec.mag())
                if mag > 1e-6:
                    dv.normal = vec / mag
                    dv.distance = mag
                else:
                    dv.normal = Vec(0.0, 0.0, 1.0)
                    dv.distance = 0.0
                side_modified = True

    if isinstance(d_alpha_by_index, Mapping):
        for k_str in sorted(d_alpha_by_index.keys(), key=lambda s: int(s)):
            try:
                li = int(k_str)
                da = float(d_alpha_by_index[k_str])  # type: ignore[arg-type]
            except (TypeError, ValueError):
                continue
            if 0 <= li < vcnt and abs(da) >= 1e-6:
                dv = verts_list[li]
                dv.alpha = max(0.0, min(255.0, float(dv.alpha) + da * 255.0))
                side_modified = True

    return side_modified


def _downsample_disp_rowset(
    block: Keyvalues,
    *,
    stride: int,
    new_count: int,
) -> None:
    """Subsample a 17-entry (or 16-quad) ``dispinfo`` rowset block by factor 2 into *new_count*."""

    rows_by_idx: dict[int, list[str]] = {}
    for child in block:
        key_l = child.name.lower()
        if key_l.startswith("row"):
            try:
                rows_by_idx[int(key_l[3:])] = str(child.value).split()
            except ValueError:
                continue
    new_children: list[Keyvalues] = []
    for y in range(new_count):
        src_tokens = rows_by_idx.get(2 * y, [])
        sampled: list[str] = []
        for x in range(new_count):
            base = (2 * x) * stride
            if base + stride <= len(src_tokens):
                sampled.extend(src_tokens[base : base + stride])
            elif stride == 1:
                sampled.append("0")
            else:
                sampled.extend(["0"] * stride)
        new_children.append(Keyvalues(f"row{y}", " ".join(sampled)))
    block.clear()
    block.extend(new_children)


def downsample_displacement_side_power4_to_power3(vmf: VMF, side: Side) -> Side | None:
    """Return a seam-safe Power-3 (9x9) copy of a Power-4 (17x17) displacement ``Side``.

    Uses strictly the public ``Side.export()`` -> ``Keyvalues`` -> ``Side.parse()`` contract
    (never touching private ``srctools`` attributes) and samples every second grid vertex
    ``(2*x, 2*y)`` so all four corners and seam edges remain watertight with neighbors.
    """

    if not getattr(side, "is_disp", False):
        return None
    try:
        power = int(getattr(side, "disp_power", 0) or 0)
    except (TypeError, ValueError) as exc:
        raise SrctoolsContractError(f"Invalid srctools Side.disp_power: {exc}") from exc
    if power != 4:
        return None
    verts = get_displacement_vertices(side)
    if verts is None or len(verts) != 17 * 17:
        raise SrctoolsContractError(
            f"Expected 289 vertices for Power-4 displacement, got {0 if verts is None else len(verts)}"
        )

    buf = io.StringIO()
    with c_numeric_locale():
        side.export(buf)
        parsed = Keyvalues.parse(buf.getvalue(), "<power4_downsample>")
        side_kv = parsed.find_key("side")
        disp_kv = side_kv.find_key("dispinfo")
        disp_kv["power"] = "3"
        rowset_specs: dict[str, tuple[int, int]] = {
            "normals": (3, 9),
            "distances": (1, 9),
            "offsets": (3, 9),
            "offset_normals": (3, 9),
            "alphas": (1, 9),
            "triangle_tags": (2, 8),
            "multiblend": (3, 9),
            "alphablend": (4, 9),
            "multiblend_color_0": (3, 9),
            "multiblend_color_1": (3, 9),
            "multiblend_color_2": (3, 9),
            "multiblend_color_3": (3, 9),
        }
        for sub in disp_kv:
            if sub.has_children():
                spec = rowset_specs.get(sub.name.lower())
                if spec is not None:
                    _downsample_disp_rowset(sub, stride=spec[0], new_count=spec[1])
        new_side = Side.parse(VMF(), side_kv)
    new_side.map = vmf
    new_side.id = side.id
    return new_side


@dataclass(frozen=True)
class _VmfToken:
    kind: str  # "LBRACE" | "RBRACE" | "QUOTED" | "WORD"
    value: str
    start: int
    end: int


@dataclass
class _VmfAstBlock:
    name: str
    name_start: int
    open_brace: int
    close_brace: int
    properties: list[tuple[str, str, int, int]]
    children: list[_VmfAstBlock]


def _tokenize_vmf_spans(text: str) -> list[_VmfToken]:
    tokens: list[_VmfToken] = []
    idx = 1 if text.startswith("\ufeff") else 0
    limit = len(text)
    while idx < limit:
        ch = text[idx]
        if ch in (" ", "\t", "\r", "\n"):
            idx += 1
            continue
        if ch == "/" and idx + 1 < limit and text[idx + 1] == "/":
            nl = text.find("\n", idx + 2)
            idx = limit if nl < 0 else nl + 1
            continue
        if ch == "{":
            tokens.append(_VmfToken("LBRACE", "{", idx, idx + 1))
            idx += 1
            continue
        if ch == "}":
            tokens.append(_VmfToken("RBRACE", "}", idx, idx + 1))
            idx += 1
            continue
        if ch == '"':
            start = idx
            idx += 1
            chars: list[str] = []
            while idx < limit:
                cur = text[idx]
                if cur == "\\" and idx + 1 < limit:
                    chars.append(text[idx + 1])
                    idx += 2
                    continue
                if cur == '"':
                    idx += 1
                    break
                chars.append(cur)
                idx += 1
            tokens.append(_VmfToken("QUOTED", "".join(chars), start, idx))
            continue
        start = idx
        while idx < limit and text[idx] not in (" ", "\t", "\r", "\n", "{", "}", '"'):
            if text[idx] == "/" and idx + 1 < limit and text[idx + 1] == "/":
                break
            idx += 1
        tokens.append(_VmfToken("WORD", text[start:idx], start, idx))
    return tokens


def _parse_vmf_ast(tokens: list[_VmfToken]) -> list[_VmfAstBlock]:
    pos = 0
    total = len(tokens)

    def parse_sequence(stop_on_rbrace: bool) -> tuple[list[tuple[str, str, int, int]], list[_VmfAstBlock], int]:
        nonlocal pos
        props: list[tuple[str, str, int, int]] = []
        children: list[_VmfAstBlock] = []
        close_idx = len(tokens)
        while pos < total:
            tok = tokens[pos]
            if tok.kind == "RBRACE":
                if stop_on_rbrace:
                    close_idx = tok.start
                    pos += 1
                    return props, children, close_idx
                pos += 1
                continue
            if (
                tok.kind in ("WORD", "QUOTED")
                and pos + 1 < total
                and tokens[pos + 1].kind == "LBRACE"
            ):
                open_brace = tokens[pos + 1].start
                pos += 2
                c_props, c_children, c_close = parse_sequence(stop_on_rbrace=True)
                children.append(
                    _VmfAstBlock(
                        name=tok.value,
                        name_start=tok.start,
                        open_brace=open_brace,
                        close_brace=c_close,
                        properties=c_props,
                        children=c_children,
                    )
                )
                continue
            if tok.kind == "QUOTED" and pos + 1 < total and tokens[pos + 1].kind == "QUOTED":
                val_tok = tokens[pos + 1]
                props.append((tok.value, val_tok.value, tok.start, val_tok.end))
                pos += 2
                continue
            pos += 1
        return props, children, close_idx

    _top_props, top_blocks, _ = parse_sequence(stop_on_rbrace=False)
    return top_blocks


def _iter_world_solid_blocks(container: _VmfAstBlock) -> Iterator[_VmfAstBlock]:
    for child in container.children:
        cname = child.name.lower()
        if cname == "solid":
            yield child
        elif cname == "hidden":
            yield from _iter_world_solid_blocks(child)


def ensure_world_solid_visgroups(
    vmf_text: str,
    solid_visgroups: Mapping[int, Iterable[int]],
) -> str:
    """Structurally ensure target worldspawn solids carry ``visgroupid`` entries in ``editor`` blocks."""

    normalized_targets: dict[int, tuple[str, ...]] = {}
    for raw_sid, raw_vgs in solid_visgroups.items():
        sid = int(raw_sid)
        ordered_vgs = tuple(dict.fromkeys(str(int(v)) for v in raw_vgs))
        if ordered_vgs:
            normalized_targets[sid] = ordered_vgs
    if not normalized_targets:
        return vmf_text

    native = get_native_submodule("vmf_scan")
    if native is not None:
        patched_native = native.patch_world_solid_visgroups(
            vmf_text,
            [(sid, list(vgs)) for sid, vgs in normalized_targets.items()],
        )
        return vmf_text if patched_native is None else str(patched_native)

    newline = "\r\n" if "\r\n" in vmf_text else "\n"
    top_blocks = _parse_vmf_ast(_tokenize_vmf_spans(vmf_text))

    def line_start(offset: int) -> int:
        nl_idx = vmf_text.rfind("\n", 0, offset)
        return 0 if nl_idx < 0 else nl_idx + 1

    def line_indent(offset: int) -> str:
        ls = line_start(offset)
        cur = ls
        while cur < len(vmf_text) and vmf_text[cur] in (" ", "\t"):
            cur += 1
        return vmf_text[ls:cur]

    def line_end_after_newline(offset: int) -> int:
        nl_idx = vmf_text.find("\n", offset)
        return len(vmf_text) if nl_idx < 0 else nl_idx + 1

    insertions: list[tuple[int, str]] = []
    for top in top_blocks:
        if top.name.lower() != "world":
            continue
        for solid_blk in _iter_world_solid_blocks(top):
            sid_str = next((val for k, val, _, _ in solid_blk.properties if k.lower() == "id"), None)
            if sid_str is None:
                continue
            try:
                sid = int(sid_str)
            except ValueError:
                continue
            desired = normalized_targets.get(sid)
            if not desired:
                continue

            editor_blk = next((c for c in solid_blk.children if c.name.lower() == "editor"), None)
            if editor_blk is not None:
                existing = {
                    val.strip()
                    for k, val, _, _ in editor_blk.properties
                    if k.lower() == "visgroupid"
                }
                missing = [vg for vg in desired if vg not in existing]
                if not missing:
                    continue
                prop_indent = (
                    line_indent(editor_blk.properties[0][2])
                    if editor_blk.properties
                    else f"{line_indent(editor_blk.close_brace)}\t"
                )
                snippet = "".join(f'{prop_indent}"visgroupid" "{vg}"{newline}' for vg in missing)
                anchors = [
                    prop for prop in editor_blk.properties if prop[0].lower() in ("groupid", "color")
                ]
                if anchors:
                    insert_pos = line_end_after_newline(anchors[-1][3])
                else:
                    insert_pos = line_start(editor_blk.close_brace)
                insertions.append((insert_pos, snippet))
            else:
                solid_indent = line_indent(solid_blk.close_brace)
                ed_indent = f"{solid_indent}\t"
                prop_indent = f"{ed_indent}\t"
                vg_lines = "".join(f'{prop_indent}"visgroupid" "{vg}"{newline}' for vg in desired)
                snippet = (
                    f"{ed_indent}editor{newline}"
                    f"{ed_indent}{{{newline}"
                    f"{vg_lines}"
                    f"{ed_indent}}}{newline}"
                )
                insertions.append((line_start(solid_blk.close_brace), snippet))

    if not insertions:
        return vmf_text

    patched = vmf_text
    for insert_pos, snippet in sorted(insertions, key=lambda item: item[0], reverse=True):
        patched = patched[:insert_pos] + snippet + patched[insert_pos:]
    return patched


def export_vmf_text(
    vmf: VMF,
    *,
    world_solid_visgroups: Mapping[int, Iterable[int]] | None = None,
    inc_version: bool = False,
) -> str:
    """Serialize *vmf* via ``srctools`` and attach any worldspawn-solid ``visgroupid`` assignments."""

    exported = vmf.export(inc_version=inc_version)
    if exported is None:  # pragma: no cover - defensive
        raise SrctoolsContractError("srctools VMF.export() returned None without a destination stream")
    if world_solid_visgroups:
        exported = ensure_world_solid_visgroups(exported, world_solid_visgroups)
    return exported


__all__ = [
    "SrctoolsContractError",
    "apply_displacement_deltas_to_side",
    "downsample_displacement_side_power4_to_power3",
    "ensure_world_solid_visgroups",
    "export_vmf_text",
    "find_or_create_visgroup",
    "get_displacement_vertices",
    "index_displacement_sides",
    "iter_vmf_solids",
]
