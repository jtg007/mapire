"""Deterministic, balanced test-file sharding for cross-platform GitHub Actions CI.

Splits ``tests/test_*.py`` across ``N`` parallel CI shards using LPT (longest-processing-time)
bin packing weighted by known heavy suites + file size so every shard finishes in roughly the
same wall-clock time on both Linux and Windows with zero duplicate or dropped test files.

Usage:
    python -m tools.ci_test_shards --shard 1 --shards 4
    python -m tools.ci_test_shards --shard 1 --shards 4 --run -- -q -n 2 --dist=loadscope
"""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
from typing import Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Empirical relative runtime weights (in virtual KB) for suites with heavy terrain/Qt/subprocess work
# so the slowest files are always spread across distinct shards instead of clustering on one runner.
_HEAVY_SUITE_BONUS_WEIGHT: dict[str, int] = {
    "tests/test_props.py": 180_000,
    "tests/test_random_variant.py": 160_000,
    "tests/test_release_candidate.py": 150_000,
    "tests/test_full_program_flow.py": 140_000,
    "tests/test_editor_session_and_services.py": 130_000,
    "tests/test_runtime_smoke_official.py": 120_000,
    "tests/test_runtime_smoke.py": 110_000,
    "tests/test_vis_optimization.py": 110_000,
    "tests/test_editor_wave1_caching.py": 100_000,
    "tests/test_simple_mode.py": 100_000,
    "tests/test_world_hull.py": 95_000,
    "tests/test_qt_widget_lifecycle.py": 90_000,
    "tests/test_canyon_shaping.py": 90_000,
    "tests/test_prop_distribution.py": 85_000,
    "tests/test_seed_sweep.py": 85_000,
    "tests/test_minimap_dock.py": 80_000,
    "tests/test_route_tuning.py": 80_000,
    "tests/test_sculpt.py": 75_000,
    "tests/test_skybox_3d.py": 75_000,
    "tests/test_map_tools_and_3d.py": 75_000,
    "tests/test_vmf_2d_view.py": 75_000,
    "tests/test_vmf_visgroups_sanitizer_and_rebase.py": 115_000,
    "tests/test_vmf_atmosphere_audit_and_leaks.py": 100_000,
    "tests/test_vmf_empires_gameplay_and_io.py": 95_000,
    "tests/test_vmf_material_swap_and_vis.py": 95_000,
    "tests/test_vmf_entity_outliner_and_batch.py": 85_000,
    "tests/test_vmf_sculpt_reground_and_edit.py": 85_000,
}


def discover_test_files(root: Path = PROJECT_ROOT) -> tuple[str, ...]:
    """Return sorted POSIX-relative ``tests/test_*.py`` paths below ``root``."""

    tests_dir = Path(root) / "tests"
    if not tests_dir.is_dir():
        return ()
    return tuple(
        sorted(
            path.relative_to(root).as_posix()
            for path in tests_dir.glob("test_*.py")
            if path.is_file()
        )
    )


def _suite_weight(root: Path, rel_path: str) -> int:
    # Normalize CRLF -> LF so Windows and Linux runners produce identical balanced shards.
    size = len((Path(root) / rel_path).read_bytes().replace(b"\r\n", b"\n"))
    return int(size) + int(_HEAVY_SUITE_BONUS_WEIGHT.get(rel_path, 0))


def partition_test_files(
    files: Sequence[str],
    shards: int,
    *,
    root: Path = PROJECT_ROOT,
) -> tuple[tuple[str, ...], ...]:
    """Partition ``files`` into ``shards`` balanced, disjoint, deterministic buckets."""

    if shards < 1:
        raise ValueError(f"shards must be >= 1, got {shards}")
    buckets: list[list[str]] = [[] for _ in range(shards)]
    loads: list[int] = [0] * shards

    weighted = sorted(
        ((_suite_weight(root, rel), rel) for rel in files),
        key=lambda item: (-item[0], item[1]),
    )
    for weight, rel in weighted:
        target = min(range(shards), key=lambda idx: (loads[idx], len(buckets[idx]), idx))
        buckets[target].append(rel)
        loads[target] += weight

    return tuple(tuple(sorted(bucket)) for bucket in buckets)


def select_shard(shard_index_1based: int, shards: int, *, root: Path = PROJECT_ROOT) -> tuple[str, ...]:
    """Return the sorted POSIX test file list for 1-based ``shard_index_1based`` of ``shards``."""

    if shards < 1:
        raise ValueError(f"shards must be >= 1, got {shards}")
    if not 1 <= shard_index_1based <= shards:
        raise ValueError(f"shard must be in 1..{shards}, got {shard_index_1based}")
    files = discover_test_files(root)
    return partition_test_files(files, shards, root=root)[shard_index_1based - 1]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="List or execute a balanced CI pytest shard.")
    parser.add_argument("--shard", type=int, required=True, help="1-based shard index.")
    parser.add_argument("--shards", type=int, required=True, help="Total number of shards.")
    parser.add_argument("--root", type=Path, default=PROJECT_ROOT, help="Repository root.")
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute pytest on the selected shard (pass extra pytest args after '--').",
    )
    args, extra = parser.parse_known_args(argv)
    if extra and extra[0] == "--":
        extra = extra[1:]

    selected = select_shard(args.shard, args.shards, root=args.root)
    if not args.run:
        for rel in selected:
            print(rel)
        return 0

    print(f"CI shard {args.shard}/{args.shards}: {len(selected)} test file(s)", flush=True)
    if not selected:
        return 0
    cmd = [sys.executable, "-m", "pytest", *selected, *extra]
    return int(subprocess.run(cmd, cwd=args.root).returncode)


if __name__ == "__main__":
    raise SystemExit(main())
