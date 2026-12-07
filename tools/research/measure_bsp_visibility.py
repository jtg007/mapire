#!/usr/bin/env python3
"""Measure potentially visible clusters in one or more compiled Source BSPs.

Usage: python3 tools/research/measure_bsp_visibility.py [--project <map.project.json>] <map.bsp> [<comparison.bsp> ...]

Reads SDK 2013 LUMP_VISIBILITY (4). Its header stores PVS and PAS row
offsets. Only the PVS rows enter the visibility statistics. The compressed
visibility lump size includes the offset table and the PAS.

With a project, compares directed PVS pairs at fixed world positions. Eyes
and targets share a uniform grid above the project's HeightField. Reported
pairs include only points with a valid cluster in every compared BSP.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import math
from pathlib import Path
import struct
import sys


PLANES_LUMP, VISIBILITY_LUMP, NODES_LUMP, LEAFS_LUMP, MODELS_LUMP = 1, 4, 5, 10, 14
BSP_HEADER_BYTES = 8 + 64 * 16 + 4
CONTENTS_SOLID = 1  # SDK 2013 bspflags.h
SOLID_SAMPLE = -1
UNCLUSTERED_SAMPLE = -2
SAMPLE_SPACING_HU = 1024.0

WorldPoint = tuple[float, float, float]
BspLumps = dict[int, tuple[int, bytes]]


def read_bsp_lumps(path: Path, indices: tuple[int, ...]) -> BspLumps:
    with path.open("rb") as stream:
        header = stream.read(BSP_HEADER_BYTES)
        if len(header) != BSP_HEADER_BYTES or header[:4] != b"VBSP":
            raise ValueError("not a Source BSP")
        version, = struct.unpack_from("<i", header, 4)
        if version not in (19, 20, 21):
            raise ValueError(f"unsupported BSP version {version}")

        file_size = stream.seek(0, 2)
        lumps = {}
        for index in indices:
            offset, length, lump_version, uncompressed_size = struct.unpack_from("<iiiI", header, 8 + index * 16)
            if not length:
                if index == VISIBILITY_LUMP:
                    raise ValueError("no visibility data (run VVIS first)")
                raise ValueError(f"lump {index} is empty")
            if offset < BSP_HEADER_BYTES or length < 0 or offset + length > file_size:
                raise ValueError(f"lump {index} lies outside the BSP")
            stream.seek(offset)
            lump = stream.read(length)
            if uncompressed_size or lump.startswith(b"LZMA"):
                raise ValueError(f"whole-lump LZMA compression is unsupported (lump {index})")
            if len(lump) != length:
                raise ValueError(f"truncated lump {index}")
            lumps[index] = lump_version, lump
    return lumps


def _decode_pvs_row(lump: bytes, offset: int, row_bytes: int) -> int:
    """Decode one little-endian bitset, where a zero byte starts a run of zeros."""

    decoded = bytearray()
    while len(decoded) < row_bytes:
        if offset >= len(lump):
            raise ValueError("truncated PVS row")
        value = lump[offset]
        offset += 1
        if value:
            decoded.append(value)
            continue

        if offset >= len(lump):
            raise ValueError("truncated PVS zero run")
        run_length = lump[offset]
        offset += 1
        if not 0 < run_length <= row_bytes - len(decoded):
            raise ValueError("invalid PVS zero run length")
        decoded.extend(bytes(run_length))
    return int.from_bytes(decoded, "little")


def pvs_rows(lump: bytes) -> list[int]:
    if len(lump) < 4:
        raise ValueError("truncated visibility header")
    cluster_count, = struct.unpack_from("<i", lump)
    data_start = 4 + cluster_count * 8
    if cluster_count <= 0 or data_start >= len(lump):
        raise ValueError("invalid visibility cluster count")
    rows = []
    row_bytes = (cluster_count + 7) // 8
    cluster_bits = (1 << cluster_count) - 1
    for cluster in range(cluster_count):
        offset, = struct.unpack_from("<i", lump, 4 + cluster * 8)
        if not data_start <= offset < len(lump):
            raise ValueError(f"PVS offset for cluster {cluster} lies outside the row data")
        rows.append(_decode_pvs_row(lump, offset, row_bytes) & cluster_bits)
    return rows


def locate_samples(lumps: BspLumps, points: list[WorldPoint], cluster_count: int) -> list[int]:
    """Walk from the world model headnode to each sample's leaf."""

    leaf_version, leaf_data = lumps[LEAFS_LUMP]
    leaf_formats = {0: "<ih50x", 1: "<ih26x"}
    leaf_format = leaf_formats.get(leaf_version)
    if leaf_format is None:
        raise ValueError(f"unsupported leaf lump version {leaf_version}")
    model_data = lumps[MODELS_LUMP][1]
    if len(model_data) < 48 or len(model_data) % 48:
        raise ValueError("invalid model lump size")
    headnode, = struct.unpack_from("<i", model_data, 36)
    planes = list(struct.iter_unpack("<4f4x", lumps[PLANES_LUMP][1]))
    nodes = list(struct.iter_unpack("<iii20x", lumps[NODES_LUMP][1]))
    leaves = list(struct.iter_unpack(leaf_format, leaf_data))

    clusters = []
    for x, y, z in points:
        node = headnode
        steps = 0
        while node >= 0:
            if node >= len(nodes) or steps >= len(nodes):
                raise ValueError("invalid BSP node reference or cycle")
            plane, front, back = nodes[node]
            if not 0 <= plane < len(planes):
                raise ValueError("node plane reference lies outside the plane lump")
            nx, ny, nz, distance = planes[plane]
            node = front if nx * x + ny * y + nz * z >= distance else back
            steps += 1
        leaf = -node - 1
        if leaf >= len(leaves):
            raise ValueError("node leaf reference lies outside the leaf lump")
        contents, cluster = leaves[leaf]
        if contents & CONTENTS_SOLID:
            clusters.append(SOLID_SAMPLE)
        elif cluster < 0:
            clusters.append(UNCLUSTERED_SAMPLE)
        elif cluster >= cluster_count:
            raise ValueError("leaf cluster reference lies outside the PVS")
        else:
            clusters.append(cluster)
    return clusters


def sample_project(path: Path) -> tuple[list[WorldPoint], float]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    from core import generate_terrain, load_project
    from core.analysis.sightlines import SDK2013_VIEW_HEIGHT_HU

    state = load_project(path)
    field = (state.terrain_result or generate_terrain(state)).heightfield
    width, height = field.world_width_hu, field.world_height_hu
    cols, rows = math.ceil(width / SAMPLE_SPACING_HU), math.ceil(height / SAMPLE_SPACING_HU)
    points = []
    for row in range(rows):
        y = ((row + 0.5) / rows - 0.5) * height
        for col in range(cols):
            x = ((col + 0.5) / cols - 0.5) * width
            points.append((x, y, field.sample_world(x, y) + SDK2013_VIEW_HEIGHT_HU))
    return points, SDK2013_VIEW_HEIGHT_HU


def _nearest_rank_p95(values: list[int]) -> int:
    return sorted(values)[(95 * len(values) + 99) // 100 - 1]


def sample_pair_counts(pvs: list[int], clusters: list[int]) -> list[int]:
    """Count PVS-visible targets for each camera, excluding its own sample."""

    targets_by_cluster = Counter(clusters)
    visible_by_camera_cluster = {}
    for camera in targets_by_cluster:
        row = pvs[camera]
        visible_by_camera_cluster[camera] = sum(
            targets for cluster, targets in targets_by_cluster.items() if row & (1 << cluster)
        ) - bool(row & (1 << camera))
    return [visible_by_camera_cluster[cluster] for cluster in clusters]


@dataclass(frozen=True)
class VisibilityReport:
    path: Path
    compressed_bytes: int
    pvs: list[int]
    sample_clusters: list[int]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--project", type=Path, help="V2 project used for matched-world terrain samples")
    parser.add_argument("bsp", nargs="+", type=Path, help="compiled BSPs to report in comparison order")
    args = parser.parse_args(argv)

    points = []
    indices = (VISIBILITY_LUMP,)
    if args.project is not None:
        try:
            points, eye_height = sample_project(args.project)
        except (OSError, ValueError) as error:
            print(f"{args.project}: {error}", file=sys.stderr)
            return 2
        indices += (PLANES_LUMP, NODES_LUMP, LEAFS_LUMP, MODELS_LUMP)

    reports = []
    for path in args.bsp:
        try:
            lumps = read_bsp_lumps(path, indices)
            lump = lumps[VISIBILITY_LUMP][1]
            pvs = pvs_rows(lump)
            sample_clusters = locate_samples(lumps, points, len(pvs)) if points else []
        except (OSError, ValueError, struct.error) as error:
            print(f"{path}: {error}", file=sys.stderr)
            return 2
        reports.append(VisibilityReport(path, len(lump), pvs, sample_clusters))

    common_indices = []
    if points:
        common_indices = [
            index for index in range(len(points)) if all(report.sample_clusters[index] >= 0 for report in reports)
        ]
        print(f"Matched-world PVS samples: {len(points)} uniform cell centres "
              f"(spacing up to {SAMPLE_SPACING_HU:g} HU), {eye_height:g} HU above the project HeightField")
        print(f"  {len(common_indices)} positions valid in every BSP, directed pairs exclude each eye's own point")

    for report in reports:
        counts = [row.bit_count() for row in report.pvs]
        cluster_count = len(report.pvs)
        mean = sum(counts) / cluster_count
        print(report.path)
        print(f"  visibility clusters: {cluster_count}")
        print(f"  compressed visibility lump: {report.compressed_bytes} bytes")
        print(f"  potentially visible clusters: mean {mean:.3f} ({mean / cluster_count:.2%}), "
              f"p95 {_nearest_rank_p95(counts)}, max {max(counts)}")
        if points:
            solid = report.sample_clusters.count(SOLID_SAMPLE)
            unclustered = report.sample_clusters.count(UNCLUSTERED_SAMPLE)
            print(f"  world samples: {solid} solid, {unclustered} unclustered")
            if len(common_indices) < 2:
                print("  too few common samples for matched-world PVS pairs")
                continue
            per_eye = sample_pair_counts(report.pvs, [report.sample_clusters[index] for index in common_indices])
            targets_per_eye = len(per_eye) - 1
            total_pairs = len(per_eye) * targets_per_eye
            visible_pairs = sum(per_eye)
            p95 = _nearest_rank_p95(per_eye)
            print(f"  potentially visible world pairs: {visible_pairs}/{total_pairs} ({visible_pairs / total_pairs:.2%}), "
                  f"p95 per eye {p95}/{targets_per_eye} ({p95 / targets_per_eye:.2%})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
