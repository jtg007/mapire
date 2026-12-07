"""Canonical text serialization for the limited Phase-7 VMF document model."""

from __future__ import annotations

from functools import lru_cache
import math
import re

from .document import DisplacementInfo, Point3D, Side, Solid, VMFDocument, VMFEntity, VersionInfo, Visgroup, World

_CTRL_RE = re.compile(r"[\x00-\x08\x0a-\x1f]")
_INDENTS: tuple[str, ...] = tuple("    " * i for i in range(12))
_ALLOWED_VERTS_10 = " ".join("-1" for _ in range(10))
_ROW_KEYS: tuple[str, ...] = tuple(f"row{i}" for i in range(65))


def format_float(value: float) -> str:
    """Format a finite World-HU value canonically to six decimal places.

    Fixed decimal formatting bounds serialization error to half a micro-HU,
    removes needless binary-float tails, strips redundant zeroes, and maps
    both signed zero representations to ``0``.  This is a text policy only;
    source sampling always retains Float64 absolute heights before writing.
    """

    number = value if type(value) is float else float(value)
    if not math.isfinite(number):
        raise ValueError("VMF floats must be finite")
    if -0.0000005 < number < 0.0000005:
        return "0"
    if number.is_integer() and -1e15 < number < 1e15:
        return str(int(number))
    rendered = f"{number:.6f}".rstrip("0").rstrip(".")
    return "0" if rendered == "-0" else rendered


def _quote(value: object) -> str:
    text = value if type(value) is str else str(value)
    if '"' in text or "\n" in text or "\r" in text:
        raise ValueError("VMF property values may not contain quotes or newlines")
    return f'"{text}"'


def _quote_entity(value: object) -> str:
    text = value if type(value) is str else str(value)
    if "\n" in text or "\r" in text:
        raise ValueError("VMF entity property values may not contain newlines")
    if _CTRL_RE.search(text) is not None:
        raise ValueError("VMF entity property values may not contain control characters")
    if "\\" in text or '"' in text:
        text = text.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{text}"'


@lru_cache(maxsize=32)
def _cached_constant_rows(dimension: int, vertex_value: str) -> tuple[str, ...]:
    row = " ".join((vertex_value,) * dimension)
    return (row,) * dimension


@lru_cache(maxsize=16)
def _cached_triangle_tag_rows(power: int) -> tuple[str, ...]:
    cells = 2**power
    row = " ".join(("0",) * (2 * cells))
    return (row,) * cells


@lru_cache(maxsize=16)
def _cached_zero_alpha_rows(dimension: int) -> tuple[str, ...]:
    row = " ".join(("0",) * dimension)
    return (row,) * dimension


@lru_cache(maxsize=16)
def _cached_unit_z_normal_row(dimension: int) -> str:
    return " ".join(("0 0 1",) * dimension)


class VMFWriter:
    """Serialize only the document blocks Phase 7 creates, in fixed order."""

    def to_text(self, document: VMFDocument) -> str:
        """Return canonical LF-terminated VMF text for ``document``."""

        lines: list[str] = []
        self._write_versioninfo(lines, document.versioninfo)
        if document.visgroups:
            self._write_visgroups(lines, document.visgroups)
        self._write_world(lines, document.world)
        for entity in document.entities:
            self._write_entity(lines, entity)
        return "\n".join(lines) + "\n"

    @staticmethod
    def _open(lines: list[str], indent: int, name: str) -> None:
        pad = _INDENTS[indent]
        lines.append(f"{pad}{name}")
        lines.append(f"{pad}{{")

    @staticmethod
    def _close(lines: list[str], indent: int) -> None:
        lines.append(f"{_INDENTS[indent]}}}")

    @staticmethod
    def _property(lines: list[str], indent: int, key: str, value: object) -> None:
        lines.append(f"{_INDENTS[indent]}{_quote(key)} {_quote(value)}")

    @staticmethod
    def _entity_property(lines: list[str], indent: int, key: str, value: object) -> None:
        lines.append(f"{_INDENTS[indent]}{_quote_entity(key)} {_quote_entity(value)}")

    def _write_versioninfo(self, lines: list[str], versioninfo: VersionInfo) -> None:
        self._open(lines, 0, "versioninfo")
        for key in ("editorversion", "editorbuild", "mapversion", "formatversion", "prefab"):
            self._property(lines, 1, key, getattr(versioninfo, key))
        self._close(lines, 0)

    def _write_visgroups(self, lines: list[str], visgroups: tuple[Visgroup, ...]) -> None:
        self._open(lines, 0, "visgroups")
        for visgroup in visgroups:
            self._open(lines, 1, "visgroup")
            self._property(lines, 2, "name", visgroup.name)
            self._property(lines, 2, "visgroupid", visgroup.id)
            self._property(lines, 2, "color", " ".join(str(channel) for channel in visgroup.color))
            self._close(lines, 1)
        self._close(lines, 0)

    def _write_world(self, lines: list[str], world: World) -> None:
        self._open(lines, 0, "world")
        self._property(lines, 1, "id", world.vmf_id)
        self._property(lines, 1, "classname", world.classname)
        self._property(lines, 1, "mapversion", world.mapversion)
        for key, value in world.properties:
            self._property(lines, 1, key, value)
        for solid in world.solids:
            self._write_solid(lines, solid)
        self._close(lines, 0)

    def _write_entity(self, lines: list[str], entity: VMFEntity) -> None:
        self._open(lines, 0, "entity")
        self._entity_property(lines, 1, "id", entity.entity_id)
        self._entity_property(lines, 1, "classname", entity.classname)
        for key, value in entity.properties:
            self._entity_property(lines, 1, key, value)
        for solid in entity.solids:
            self._write_solid(lines, solid)
        if entity.connections:
            self._open(lines, 1, "connections")
            for output_name, target_spec in entity.connections:
                self._property(lines, 2, output_name, target_spec)
            self._close(lines, 1)
        if entity.visgroup_id is not None:
            self._write_editor(lines, 1, entity.visgroup_id)
        self._close(lines, 0)

    def _write_solid(self, lines: list[str], solid: Solid) -> None:
        self._open(lines, 1, "solid")
        self._property(lines, 2, "id", solid.vmf_id)
        if solid.visgroup_id is not None:
            self._write_editor(lines, 2, solid.visgroup_id)
        for side in solid.sides:
            self._write_side(lines, side)
        self._close(lines, 1)

    def _write_editor(self, lines: list[str], indent: int, visgroup_id: int) -> None:
        self._open(lines, indent, "editor")
        self._property(lines, indent + 1, "visgroupshown", "1")
        self._property(lines, indent + 1, "visgroupautoshown", "1")
        self._property(lines, indent + 1, "visgroupid", visgroup_id)
        self._close(lines, indent)

    def _write_side(self, lines: list[str], side: Side) -> None:
        self._open(lines, 2, "side")
        self._property(lines, 3, "id", side.vmf_id)
        self._property(lines, 3, "plane", self._format_plane(side.plane))
        self._property(lines, 3, "material", side.material)
        self._property(lines, 3, "uaxis", side.uaxis)
        self._property(lines, 3, "vaxis", side.vaxis)
        self._property(lines, 3, "rotation", side.rotation)
        self._property(lines, 3, "lightmapscale", side.lightmapscale)
        self._property(lines, 3, "smoothing_groups", side.smoothing_groups)
        if side.displacement is not None:
            self._write_displacement(lines, side.displacement)
        self._close(lines, 2)

    def _write_displacement(self, lines: list[str], displacement: DisplacementInfo) -> None:
        self._open(lines, 3, "dispinfo")
        self._property(lines, 4, "power", displacement.power)
        self._property(lines, 4, "startposition", self._format_bracket_point(displacement.start_position))
        self._property(lines, 4, "flags", displacement.flags)
        self._property(lines, 4, "elevation", format_float(displacement.elevation))
        self._property(lines, 4, "subdiv", displacement.subdiv)
        self._write_rows(lines, "normals", self._normal_rows(displacement), 4)
        self._write_rows(lines, "distances", self._distance_rows(displacement), 4)
        # Hammer-canonical complete blocks (D-094).  Hammer writes one row per
        # displacement vertex row for offsets/offset_normals/alphas, one row
        # per cell row for triangle_tags, and a single ``"10"`` key for
        # allowed_verts.  VBSP reads every one of these forms.
        dimension = 2**displacement.power + 1
        self._write_rows(lines, "offsets", self._constant_rows(dimension, "0 0 0"), 4)
        self._write_rows(lines, "offset_normals", self._constant_rows(dimension, "0 0 1"), 4)
        self._write_rows(lines, "alphas", self._alpha_rows(displacement), 4)
        self._write_rows(lines, "triangle_tags", self._triangle_tag_rows(displacement.power), 4)
        self._open(lines, 4, "allowed_verts")
        lines.append(f'{_INDENTS[5]}"10" "{_ALLOWED_VERTS_10}"')
        self._close(lines, 4)
        self._close(lines, 3)

    def _write_rows(self, lines: list[str], name: str, rows: tuple[str, ...], indent: int) -> None:
        pad = _INDENTS[indent]
        row_pad = _INDENTS[indent + 1]
        lines.append(f"{pad}{name}")
        lines.append(f"{pad}{{")
        for index, row in enumerate(rows):
            rk = _ROW_KEYS[index] if index < len(_ROW_KEYS) else f"row{index}"
            lines.append(f'{row_pad}"{rk}" "{row}"')
        lines.append(f"{pad}}}")

    @staticmethod
    def _normal_rows(displacement: DisplacementInfo) -> tuple[str, ...]:
        normals = displacement.normals
        dim = len(normals)
        if all(n.x == 0.0 and n.y == 0.0 and n.z == 1.0 for row in normals for n in row):
            row_str = _cached_unit_z_normal_row(dim)
            return (row_str,) * dim
        out: list[str] = []
        for row in normals:
            if all(n.x == 0.0 and n.y == 0.0 and n.z == 1.0 for n in row):
                out.append(_cached_unit_z_normal_row(len(row)))
            else:
                out.append(
                    " ".join(
                        "0 0 1"
                        if (n.x == 0.0 and n.y == 0.0 and n.z == 1.0)
                        else f"{format_float(n.x)} {format_float(n.y)} {format_float(n.z)}"
                        for n in row
                    )
                )
        return tuple(out)

    @staticmethod
    def _distance_rows(displacement: DisplacementInfo) -> tuple[str, ...]:
        return tuple(" ".join(format_float(distance) for distance in row) for row in displacement.distances)

    @staticmethod
    def _constant_rows(dimension: int, vertex_value: str) -> tuple[str, ...]:
        return _cached_constant_rows(dimension, vertex_value)

    @staticmethod
    def _alpha_rows(displacement: DisplacementInfo) -> tuple[str, ...]:
        """Return one integer alpha row per displacement row (zeros if unset)."""

        if displacement.alphas is None:
            dimension = 2**displacement.power + 1
            return _cached_zero_alpha_rows(dimension)
        return tuple(" ".join(map(str, row)) for row in displacement.alphas)

    @staticmethod
    def _triangle_tag_rows(power: int) -> tuple[str, ...]:
        """Return zero triangle tags in Hammer's layout.

        A power ``p`` displacement has ``2**p`` cell rows with ``2**p`` cells
        each and two triangles per cell, so Hammer writes ``2**p`` rows of
        ``2 * 2**p`` values.
        """

        return _cached_triangle_tag_rows(power)

    @staticmethod
    def _format_point(point: Point3D) -> str:
        return " ".join((format_float(point.x), format_float(point.y), format_float(point.z)))

    def _format_plane(self, plane: tuple[Point3D, Point3D, Point3D]) -> str:
        return " ".join(f"({self._format_point(point)})" for point in plane)

    def _format_bracket_point(self, point: Point3D) -> str:
        return f"[{self._format_point(point)}]"
