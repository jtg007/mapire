"""Guardrails ensuring GitHub Actions CI test sharding covers 100% of test files with zero drift."""

from __future__ import annotations

from pathlib import Path

import pytest

from tools.ci_test_shards import (
    PROJECT_ROOT,
    discover_test_files,
    partition_test_files,
    select_shard,
)


def test_ci_shards_partition_all_tests_disjointly_and_deterministically() -> None:
    all_files = discover_test_files(PROJECT_ROOT)
    assert len(all_files) >= 100
    assert all(f.startswith("tests/test_") and f.endswith(".py") for f in all_files)

    shards = partition_test_files(all_files, 4, root=PROJECT_ROOT)
    assert len(shards) == 4
    assert all(len(bucket) > 0 for bucket in shards)

    # Exact disjoint cover: zero dropped test files, zero duplicates across shards.
    flattened = [f for bucket in shards for f in bucket]
    assert len(flattened) == len(set(flattened)) == len(all_files)
    assert set(flattened) == set(all_files)

    # Deterministic across repeated calls and matches 1-based select_shard().
    assert partition_test_files(all_files, 4, root=PROJECT_ROOT) == shards
    for idx in range(1, 5):
        assert select_shard(idx, 4, root=PROJECT_ROOT) == shards[idx - 1]

    # Top heavy suites must spread across shards instead of piling onto one runner.
    heavy = {
        "tests/test_props.py",
        "tests/test_random_variant.py",
        "tests/test_release_candidate.py",
        "tests/test_full_program_flow.py",
    }
    heavy_shards = {idx for idx, bucket in enumerate(shards) if heavy & set(bucket)}
    assert len(heavy_shards) >= 3
    # File counts across shards stay balanced too (no starved/bloated shard).
    counts = [len(bucket) for bucket in shards]
    assert max(counts) - min(counts) <= 10


def test_ci_shards_validate_bounds() -> None:
    with pytest.raises(ValueError):
        select_shard(0, 4, root=PROJECT_ROOT)
    with pytest.raises(ValueError):
        select_shard(5, 4, root=PROJECT_ROOT)
    with pytest.raises(ValueError):
        select_shard(1, 0, root=PROJECT_ROOT)


def test_github_workflow_uses_matching_shard_count() -> None:
    workflow = (Path(PROJECT_ROOT) / ".github" / "workflows" / "build.yml").read_text(encoding="utf-8")
    assert "tools.ci_test_shards" in workflow
    assert "shard: [1, 2, 3, 4]" in workflow
    assert "OPENBLAS_NUM_THREADS" in workflow
    assert "OMP_NUM_THREADS" in workflow
