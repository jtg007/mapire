"""Structured compile profiles for fast iteration vs. final HDR release builds."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class CompileProfile(str, Enum):
    """Supported VVIS + VRAD build quality presets."""

    FAST_REGION_CORDON = "fast_region_cordon"
    QUICK_HDR = "quick_hdr"
    FAST_DRAFT = "fast_draft"
    FINAL_HDR = "final_hdr"


@dataclass(frozen=True)
class CompileProfileSpec:
    """Exact VVIS, VRAD, and VIS-optimization policy for one compile profile."""

    profile: CompileProfile
    label: str
    short_label: str
    description: str
    vvis_fast: bool
    vrad_fast: bool
    hdr: bool
    static_prop_lighting: bool
    enable_vis_optimization: bool
    hdr_only: bool = False
    cordon_only: bool = False


COMPILE_PROFILE_SPECS: dict[CompileProfile, CompileProfileSpec] = {
    CompileProfile.FAST_REGION_CORDON: CompileProfileSpec(
        profile=CompileProfile.FAST_REGION_CORDON,
        label="Fast Region (Cordon) (~5s Sliced VBSP/VVIS/VRAD -fast)",
        short_label="Fast Region (Cordon)",
        description=(
            "Ultra-fast local iteration preset (~5 seconds): slices the staged VMF to the "
            "draggable Cordon Box, seals with TOOLS/TOOLSSKYBOX, ensures test spawns, and "
            "runs VVIS -fast + VRAD -fast -hdr without touching the original VMF."
        ),
        vvis_fast=True,
        vrad_fast=True,
        hdr=True,
        static_prop_lighting=False,
        enable_vis_optimization=True,
        hdr_only=True,
        cordon_only=True,
    ),
    CompileProfile.QUICK_HDR: CompileProfileSpec(
        profile=CompileProfile.QUICK_HDR,
        label="Quick HDR Test (VVIS -fast, VRAD -hdr only)",
        short_label="Quick HDR",
        description=(
            "Fastest iteration preset (~2x faster VRAD): runs VVIS -fast and seamless VRAD -hdr "
            "(skips redundant LDR pass and -StaticPropPolys) for rapid DX9 HDR playtesting."
        ),
        vvis_fast=True,
        vrad_fast=False,
        hdr=True,
        static_prop_lighting=False,
        enable_vis_optimization=True,
        hdr_only=True,
    ),
    CompileProfile.FAST_DRAFT: CompileProfileSpec(
        profile=CompileProfile.FAST_DRAFT,
        label="Fast Draft (VVIS -fast, Seamless HDR+LDR)",
        short_label="Fast Draft",
        description=(
            "Fast iteration preset: runs VVIS -fast and seamless VRAD -both (HDR+LDR) without "
            "-StaticPropPolys so layout/gameplay changes compile quickly without VRAD -fast "
            "displacement border seams."
        ),
        vvis_fast=True,
        vrad_fast=False,
        hdr=True,
        static_prop_lighting=False,
        enable_vis_optimization=True,
        hdr_only=False,
    ),
    CompileProfile.FINAL_HDR: CompileProfileSpec(
        profile=CompileProfile.FINAL_HDR,
        label="Final HDR Release (Full VIS + HDR)",
        short_label="Final HDR Release",
        description=(
            "Release quality preset: runs full VVIS portal flow and full HDR+LDR VRAD "
            "(-both -StaticPropLighting -StaticPropPolys -textureshadows)."
        ),
        vvis_fast=False,
        vrad_fast=False,
        hdr=True,
        static_prop_lighting=True,
        enable_vis_optimization=True,
        hdr_only=False,
    ),
}

COMPILE_PROFILE_ORDER: tuple[CompileProfile, ...] = (
    CompileProfile.FAST_REGION_CORDON,
    CompileProfile.QUICK_HDR,
    CompileProfile.FAST_DRAFT,
    CompileProfile.FINAL_HDR,
)

DEFAULT_COMPILE_PROFILE = CompileProfile.FINAL_HDR


def parse_compile_profile(value: str | CompileProfile | None) -> CompileProfile:
    """Normalize a stored setting or user value into a ``CompileProfile``."""

    if isinstance(value, CompileProfile):
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        for member in CompileProfile:
            if member.value == cleaned:
                return member
    return DEFAULT_COMPILE_PROFILE


def get_compile_profile_spec(profile: CompileProfile | str) -> CompileProfileSpec:
    """Return the immutable ``CompileProfileSpec`` for ``profile``."""

    return COMPILE_PROFILE_SPECS[parse_compile_profile(profile)]


__all__ = [
    "COMPILE_PROFILE_ORDER",
    "COMPILE_PROFILE_SPECS",
    "CompileProfile",
    "CompileProfileSpec",
    "DEFAULT_COMPILE_PROFILE",
    "get_compile_profile_spec",
    "parse_compile_profile",
]
