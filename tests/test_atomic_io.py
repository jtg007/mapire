"""Cross-platform unit tests for central atomic_replace, POSIX file modes, and Windows lock retries."""

from __future__ import annotations

from dataclasses import replace
import os
from pathlib import Path
import stat
import sys
import tempfile

import pytest

from core.atomic_io import (
    atomic_replace,
    atomic_write_bytes,
    atomic_write_text,
    is_retryable_windows_lock,
    safe_unlink,
)
from core.scene.overlay import VmfOverlayDocument, save_overlay_sidecar
from core.serialization import load_project, save_project
import source.compiler.fs_utils as compiler_fs_utils
import source.minimap_overview as minimap_overview_mod
from source.vmf_scene.exporter import export_vmf_readonly_roundtrip, export_vmf_with_overlay
from source.vmf_skybox_patch import patch_vmf_skybox_file
from tests.fixtures.project import phase1_project
from tests.test_offline_invariants import _write_combined_synthetic_vmf
from tests.test_skybox_project import ATMOSPHERE, HAMMER_VMF


def test_compiler_fs_utils_shares_authoritative_core_atomic_io() -> None:
    """source.compiler.fs_utils delegates/re-exports the central atomic helpers and minimap_overview has no private fork."""

    assert compiler_fs_utils.atomic_replace is atomic_replace
    assert compiler_fs_utils.safe_unlink is safe_unlink
    assert compiler_fs_utils.is_retryable_windows_lock is is_retryable_windows_lock
    assert not hasattr(minimap_overview_mod, "_atomic_replace")


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX mode bits only")
def test_atomic_replace_normalizes_0600_tempfiles_and_preserves_existing_posix_mode(tmp_path: Path) -> None:
    """NamedTemporaryFile / mkstemp creates 0o600 files; atomic_replace must emit 0o644 or preserve existing target mode."""

    # 1) Brand-new target: 0o600 NamedTemporaryFile must NOT leave a 0o600 artifact behind.
    dst_new = tmp_path / "new_artifact.vmf"
    with tempfile.NamedTemporaryFile(dir=tmp_path, delete=False) as handle:
        handle.write(b"world {}\n")
        tmp_new = Path(handle.name)
    assert stat.S_IMODE(tmp_new.stat().st_mode) == 0o600

    atomic_replace(tmp_new, dst_new)
    assert stat.S_IMODE(dst_new.stat().st_mode) == 0o644

    # 2) Existing target with custom permissions (e.g. 0o640 or 0o755): preserve target's existing mode.
    dst_existing = tmp_path / "custom_perms.cfg"
    dst_existing.write_text("old\n", encoding="utf-8")
    os.chmod(dst_existing, 0o640)
    assert stat.S_IMODE(dst_existing.stat().st_mode) == 0o640

    with tempfile.NamedTemporaryFile(dir=tmp_path, delete=False) as handle:
        handle.write(b"updated\n")
        tmp_upd = Path(handle.name)
    assert stat.S_IMODE(tmp_upd.stat().st_mode) == 0o600

    atomic_replace(tmp_upd, dst_existing)
    assert dst_existing.read_text(encoding="utf-8") == "updated\n"
    assert stat.S_IMODE(dst_existing.stat().st_mode) == 0o640


def test_atomic_replace_windows_transient_permission_error_retry_and_exhaustion(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Simulate Windows Defender transient PermissionError on os.replace with deterministic backoff."""

    src = tmp_path / "staged.tmp"
    dst = tmp_path / "final.json"
    src.write_bytes(b'{"ok": true}\n')
    dst.write_bytes(b'{"ok": false}\n')

    real_replace = os.replace
    attempts = {"count": 0}
    recorded_delays: list[float] = []

    def transient_win_lock(a, b) -> None:
        attempts["count"] += 1
        if attempts["count"] <= 3:
            err = PermissionError(13, "The process cannot access the file because it is being used by another process")
            err.winerror = 32  # type: ignore[attr-defined]
            raise err
        real_replace(a, b)

    monkeypatch.setattr("core.atomic_io.sys.platform", "win32")
    monkeypatch.setattr("core.atomic_io.os.replace", transient_win_lock)

    atomic_replace(
        src,
        dst,
        retries=5,
        base_delay_s=0.02,
        max_delay_s=0.05,
        sleep_fn=recorded_delays.append,
    )
    assert attempts["count"] == 4
    assert recorded_delays == [pytest.approx(0.02), pytest.approx(0.04), pytest.approx(0.05)]
    assert dst.read_bytes() == b'{"ok": true}\n'
    assert not src.exists()

    # Exhausting retries surfaces the original PermissionError cleanly.
    src2 = tmp_path / "always_locked.tmp"
    src2.write_bytes(b"blocked")

    def permanent_win_lock(_a, _b) -> None:
        raise PermissionError(13, "permanently locked")

    monkeypatch.setattr("core.atomic_io.os.replace", permanent_win_lock)
    exhausted_delays: list[float] = []
    with pytest.raises(PermissionError, match="permanently locked"):
        atomic_replace(src2, dst, retries=3, base_delay_s=0.01, sleep_fn=exhausted_delays.append)
    assert len(exhausted_delays) == 2

    # On POSIX, PermissionError is not a transient sharing lock and fails immediately without retry.
    monkeypatch.setattr("core.atomic_io.sys.platform", "linux")
    posix_delays: list[float] = []
    with pytest.raises(PermissionError):
        atomic_replace(src2, dst, retries=4, base_delay_s=0.01, sleep_fn=posix_delays.append)
    assert posix_delays == []


def test_all_critical_writers_survive_transient_windows_replace_lock(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """save_project, save_overlay_sidecar, VMF scene exporters, minimap_overview, and skybox patch all retry Windows locks."""

    real_replace = os.replace
    call_counter = {"n": 0}

    def fail_every_first_attempt(a, b) -> None:
        call_counter["n"] += 1
        if call_counter["n"] % 2 == 1:
            raise PermissionError(13, "WinError 32 simulated Defender scan lock")
        real_replace(a, b)

    monkeypatch.setattr("core.atomic_io.sys.platform", "win32")
    monkeypatch.setattr("core.atomic_io.os.replace", fail_every_first_attempt)
    monkeypatch.setattr("core.atomic_io.time.sleep", lambda _s: None)

    # 1) core/serialization.py:save_project
    proj_path = tmp_path / "project.tgv2.json"
    state = replace(phase1_project(), seed=77)
    save_project(state, proj_path)
    assert load_project(proj_path).seed == 77

    # 2) core/scene/overlay.py:save_overlay_sidecar
    sidecar_path = tmp_path / "emp_test.mapire.json"
    overlay = VmfOverlayDocument(source_vmf="emp_test.vmf", source_vmf_sha256="a" * 64)
    save_overlay_sidecar(overlay, sidecar_path)
    assert sidecar_path.is_file()

    # 3) source/vmf_scene/exporter.py (both readonly roundtrip and overlay merge)
    src_vmf = _write_combined_synthetic_vmf(tmp_path / "src_map.vmf")
    ro_out = export_vmf_readonly_roundtrip(src_vmf, tmp_path / "src_map_ro.vmf")
    ov_rep = export_vmf_with_overlay(src_vmf, overlay, output_vmf_path=tmp_path / "src_map_ov.vmf")
    assert ro_out.is_file()
    assert ov_rep.output_path.is_file()

    # 4) source/minimap_overview.py:_atomic_write_bytes
    vmt_path = minimap_overview_mod._atomic_write_bytes(tmp_path / "overview.vmt", b'"UnlitGeneric" {}\n')
    assert vmt_path.read_bytes() == b'"UnlitGeneric" {}\n'

    # 5) source/vmf_skybox_patch.py:patch_vmf_skybox_file
    sky_vmf = tmp_path / "sky_patch.vmf"
    sky_vmf.write_text(HAMMER_VMF, encoding="utf-8")
    patch_vmf_skybox_file(sky_vmf, "sky20", ATMOSPHERE)
    assert '"skyname" "sky20"' in sky_vmf.read_text(encoding="utf-8")

    # Zero leftover temporary files anywhere in tmp_path.
    assert not list(tmp_path.glob("*.tmp"))
    assert not list(tmp_path.glob(".*.tmp"))
    assert call_counter["n"] >= 12

    # Also verify atomic_write_text / atomic_write_bytes direct helpers.
    txt_file = atomic_write_text(tmp_path / "sub" / "hello.txt", "hello\n")
    bin_file = atomic_write_bytes(tmp_path / "sub" / "hello.bin", b"\x01\x02")
    assert txt_file.read_text(encoding="utf-8") == "hello\n"
    assert bin_file.read_bytes() == b"\x01\x02"
