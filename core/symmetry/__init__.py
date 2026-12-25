"""Pure, deterministic, structure-preserving symmetry measurement & repair (D-165).

Pure Python + NumPy, zero Qt/UI/Source imports (AGENTS §4, §5.4).

Unlike naive half-map mirroring (which deletes edits on the opposite half, splits
center-crossing routes, and duplicates axis nodes), :func:`fix_symmetry` defaults to
``BALANCE_BOTH``:

1. Matches symmetric pairs of bases, resources, junctions, routes, build plots,
   manual props, sculpt strokes, and walkability overrides using topology-aware
   minimum-cost involution matching and gently pulls each pair onto its exact
   symmetric midpoint ``a' = 0.5 * (a + T(b))``, ``b' = T(a')``.
2. Detects center/axis elements (within ``axis_tolerance_hu`` of the fixed set of
   ``T``) and snaps them individually onto the fixed set instead of duplicating them.
3. Keeps genuinely one-sided features intact and adds their exact symmetric
   counterpart ``T(u)`` (including connected routes & mirrored endpoints).
4. Preserves route graph connectivity, editable spline ``control_points`` (centripetal
   Catmull-Rom), and smooth kink-free endpoint adjustment.

Optional explicit ``MIRROR_BE_TO_NF`` and ``MIRROR_NF_TO_BE`` strategies are also
provided while still preserving axis nodes and cross-axis main routes.
"""

from __future__ import annotations

from .convex_brushes import (
    ConvexBrushSymmetryMetrics,
    measure_convex_brushes_symmetry,
    mirror_convex_brush_mode,
    mirror_convex_brushes,
    repair_convex_brushes_symmetry,
)
from .geometry import (
    average_symmetric_yaw,
    axis_distance,
    clamp_symmetric,
    evaluate_catmull_rom,
    find_symmetric_route,
    find_symmetric_routes,
    is_self_symmetric_polyline,
    mirror_route_connection,
    project_to_axis,
    resolve_symmetry_mode,
    starter_symmetry_submode,
    symmetric_point,
    symmetric_points,
    symmetric_polylines,
    symmetric_starter_building_override,
    symmetric_transforms,
    symmetric_yaw,
    transform_point,
)
from .map_zones import (
    MapZoneSymmetryMetrics,
    measure_map_zones_symmetry,
    mirror_zone_team_for_mode,
)
from .mprefabs import (
    MprefabSymmetryMetrics,
    find_symmetric_mprefabs,
    measure_mprefabs_symmetry,
    mirror_mprefab_instances,
    mprefab_symmetric_transforms,
    repair_mprefabs_symmetry,
)
from .measure import (
    format_symmetry_report,
    measure_symmetry,
)
from .quad import (
    fix_symmetry,
)
from .types import (
    SymmetryFixOptions,
    SymmetryFixReport,
    SymmetryFixResult,
    SymmetryMeasurement,
    SymmetryMode,
    SymmetryStrategy,
)

__all__ = [
    "ConvexBrushSymmetryMetrics",
    "MapZoneSymmetryMetrics",
    "MprefabSymmetryMetrics",
    "SymmetryFixOptions",
    "SymmetryFixReport",
    "SymmetryFixResult",
    "SymmetryMeasurement",
    "SymmetryMode",
    "SymmetryStrategy",
    "average_symmetric_yaw",
    "axis_distance",
    "clamp_symmetric",
    "evaluate_catmull_rom",
    "find_symmetric_mprefabs",
    "find_symmetric_route",
    "find_symmetric_routes",
    "fix_symmetry",
    "format_symmetry_report",
    "is_self_symmetric_polyline",
    "measure_convex_brushes_symmetry",
    "measure_map_zones_symmetry",
    "measure_mprefabs_symmetry",
    "measure_symmetry",
    "mirror_convex_brush_mode",
    "mirror_convex_brushes",
    "mirror_mprefab_instances",
    "mirror_route_connection",
    "mirror_zone_team_for_mode",
    "mprefab_symmetric_transforms",
    "project_to_axis",
    "repair_mprefabs_symmetry",
    "resolve_symmetry_mode",
    "starter_symmetry_submode",
    "symmetric_point",
    "symmetric_points",
    "symmetric_polylines",
    "symmetric_starter_building_override",
    "symmetric_transforms",
    "symmetric_yaw",
    "transform_point",
]
