"""Regression tests for context-safe OpenGL resource cleanup and Linux Qt logging filters."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

from PySide6.QtCore import QLoggingCategory
from PySide6.QtGui import QOpenGLContext

from ui.app import _configure_linux_qt_logging
from ui.cloud_sea_3d import (
    _CANVAS_CLOUD_CACHE,
    _CloudSeaGpuCache,
    _get_cloud_sea_gpu_cache,
    cleanup_canvas_cloud_sea_gpu_cache,
)
from ui.gl_scene_3d import GLPropCache, GLPropInstanceCache, GLPropModel, GLPropSubmesh


class _SpyGLHandle:
    """Tracks ``destroy()`` calls without touching real GPU state (offscreen-safe)."""

    def __init__(self) -> None:
        self.destroyed = 0

    def isCreated(self) -> bool:  # noqa: N802 - mirrors QOpenGLBuffer API
        return self.destroyed == 0

    def destroy(self) -> None:
        self.destroyed += 1


def _fake_gl_model(model_path: str = "models/test/fortress.mdl", n_submeshes: int = 3) -> GLPropModel:
    subs = tuple(
        GLPropSubmesh(
            vbo=_SpyGLHandle(),  # type: ignore[arg-type]
            ibo=_SpyGLHandle(),  # type: ignore[arg-type]
            index_count=3,
            texture=_SpyGLHandle(),  # type: ignore[arg-type]
            alpha_test=False,
            no_cull=False,
            tint_rgb=(1.0, 1.0, 1.0),
        )
        for _ in range(n_submeshes)
    )
    return GLPropModel(
        model_path=model_path,
        submeshes=subs,
        bounds_min=(0.0, 0.0, 0.0),
        bounds_max=(1.0, 1.0, 1.0),
    )


def test_gl_prop_cache_defers_destruction_when_force_replaced_off_context(monkeypatch) -> None:
    """Force-replacing a cached model without an active GL context defers texture/VBO destruction."""

    cache = GLPropCache()
    old_model = _fake_gl_model(n_submeshes=3)
    cache_key = cache._norm_key("models/test/fortress.mdl", "mprefab", 0)
    cache._models[cache_key] = old_model

    # Simulate Qt main thread outside makeCurrent().
    monkeypatch.setattr(QOpenGLContext, "currentContext", staticmethod(lambda: None))
    cache.stage_parsed_model(
        "models/test/fortress.mdl",
        SimpleNamespace(submeshes=(), bounds_min=(0.0, 0.0, 0.0), bounds_max=(1.0, 1.0, 1.0)),  # type: ignore[arg-type]
        scope="mprefab",
        skin=0,
        force_replace=True,
    )

    assert cache_key not in cache._models
    assert len(cache._deferred_destroy) == 1
    assert cache._deferred_destroy[0] is old_model
    for sub in old_model.submeshes:
        assert sub.vbo.destroyed == 0  # type: ignore[attr-defined]
        assert sub.ibo.destroyed == 0  # type: ignore[attr-defined]
        assert sub.texture.destroyed == 0  # type: ignore[union-attr]

    # Draining off-context must remain a safe no-op.
    cache.drain_deferred_destroy()
    assert len(cache._deferred_destroy) == 1

    # Once a GL context is active, draining destroys all VBOs, IBOs, and textures cleanly.
    monkeypatch.setattr(QOpenGLContext, "currentContext", staticmethod(lambda: object()))
    cache.drain_deferred_destroy()
    assert cache._deferred_destroy == []
    for sub in old_model.submeshes:
        assert sub.vbo.destroyed == 1  # type: ignore[attr-defined]
        assert sub.ibo.destroyed == 1  # type: ignore[attr-defined]
        assert sub.texture.destroyed == 1  # type: ignore[union-attr]


def test_gl_prop_cache_clear_defers_off_context_and_drains_on_context(monkeypatch) -> None:
    """Clearing GLPropCache / GLPropInstanceCache off-context defers GPU destruction until current."""

    prop_cache = GLPropCache()
    model = _fake_gl_model(n_submeshes=2)
    prop_cache._models[prop_cache._norm_key("models/test/a.mdl", "", 0)] = model

    inst_cache = GLPropInstanceCache()
    fake_vbo = _SpyGLHandle()
    inst_cache._entries[("props", "models/test/a.mdl", 0)] = (1, None, fake_vbo, 1, 52)  # type: ignore[arg-type]

    monkeypatch.setattr(QOpenGLContext, "currentContext", staticmethod(lambda: None))
    prop_cache.clear()
    assert len(prop_cache._deferred_destroy) == 1
    assert all(sub.texture.destroyed == 0 for sub in model.submeshes)  # type: ignore[union-attr]

    # For non-QOpenGLBuffer fakes, clear() immediately calls destroy(); verify deferred queue itself
    # does not destroy off-context when populated directly.
    deferred_vbo = _SpyGLHandle()
    inst_cache._deferred_destroy.append(deferred_vbo)  # type: ignore[arg-type]
    inst_cache.drain_deferred_destroy()
    assert deferred_vbo.destroyed == 0

    monkeypatch.setattr(QOpenGLContext, "currentContext", staticmethod(lambda: object()))
    prop_cache.clear()
    inst_cache.drain_deferred_destroy()
    assert prop_cache._deferred_destroy == []
    assert all(sub.texture.destroyed == 1 for sub in model.submeshes)  # type: ignore[union-attr]
    assert deferred_vbo.destroyed == 1
    assert inst_cache._deferred_destroy == []


def test_cloud_sea_gpu_cache_cleanup_destroys_textures_and_vbo() -> None:
    """cleanup_canvas_cloud_sea_gpu_cache destroys both textures + VBO and evicts the canvas entry."""

    class _DummyCanvas:
        pass

    canvas = _DummyCanvas()
    cache = _get_cloud_sea_gpu_cache(canvas)
    assert isinstance(cache, _CloudSeaGpuCache)
    tex_deep = _SpyGLHandle()
    tex_wisp = _SpyGLHandle()
    quad_vbo = _SpyGLHandle()
    cache.textures["deep"] = tex_deep  # type: ignore[assignment]
    cache.textures["wisp"] = tex_wisp  # type: ignore[assignment]
    cache.vbo = quad_vbo  # type: ignore[assignment]
    cache.fog_rgb = (24, 34, 52)

    cleanup_canvas_cloud_sea_gpu_cache(canvas)

    assert canvas not in _CANVAS_CLOUD_CACHE
    assert tex_deep.destroyed == 1
    assert tex_wisp.destroyed == 1
    assert quad_vbo.destroyed == 1
    assert cache.textures == {}
    assert cache.vbo is None
    assert cache.fog_rgb is None
    # Idempotent when called a second time.
    cleanup_canvas_cloud_sea_gpu_cache(canvas)


def test_viewport_3d_cleanup_gl_invokes_cloud_sea_cleanup_and_flush_drains_caches() -> None:
    """Verify _GLCanvas3D._cleanup_gl cleans cloud-sea textures and _flush_uploads drains deferred caches."""

    ui_dir = Path(__file__).resolve().parents[1] / "ui"
    vp_tree = ast.parse((ui_dir / "viewport_3d.py").read_text(encoding="utf-8"))
    surf_tree = ast.parse((ui_dir / "gl_canvas_surface.py").read_text(encoding="utf-8"))
    cleanup_calls: set[str] = set()
    flush_calls: set[str] = set()
    for node in ast.walk(vp_tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_cleanup_gl":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        cleanup_calls.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        cleanup_calls.add(sub.func.attr)
        elif isinstance(node, ast.FunctionDef) and node.name == "_flush_uploads":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    flush_calls.add(sub.func.attr)
    surf_cleanup_calls: set[str] = set()
    for node in ast.walk(surf_tree):
        if isinstance(node, ast.FunctionDef) and node.name in (
            "cleanup_canvas_gl_lifecycle",
            "destroy_canvas_gl_resources_in_context",
        ):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call):
                    if isinstance(sub.func, ast.Name):
                        surf_cleanup_calls.add(sub.func.id)
                    elif isinstance(sub.func, ast.Attribute):
                        surf_cleanup_calls.add(sub.func.attr)

    assert "cleanup_canvas_gl_lifecycle" in cleanup_calls
    assert "destroy_canvas_gl_resources_in_context" in surf_cleanup_calls
    assert "cleanup_canvas_cloud_sea_gpu_cache" in surf_cleanup_calls
    assert "drain_deferred_destroy" in flush_calls


def test_configure_linux_qt_logging_silences_kdirmodel_warnings_only(monkeypatch) -> None:
    """Linux startup filter suppresses benign KDE KDirModel warnings without muting Qt/OpenGL warnings."""

    try:
        monkeypatch.setattr("ui.app.sys.platform", "linux")
        QLoggingCategory.setFilterRules("")
        _configure_linux_qt_logging()

        kdir = QLoggingCategory("kf.kio.widgets.kdirmodel")
        default_cat = QLoggingCategory("default")
        gl_cat = QLoggingCategory("qt.opengl")

        assert kdir.isWarningEnabled() is False
        assert kdir.isCriticalEnabled() is True
        assert default_cat.isWarningEnabled() is True
        assert gl_cat.isWarningEnabled() is True

        # Non-Linux platforms must be a no-op.
        QLoggingCategory.setFilterRules("")
        monkeypatch.setattr("ui.app.sys.platform", "win32")
        _configure_linux_qt_logging()
        assert QLoggingCategory("kf.kio.widgets.kdirmodel").isWarningEnabled() is True
    finally:
        QLoggingCategory.setFilterRules("")
