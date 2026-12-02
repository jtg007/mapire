"""Smoke-only closed-world geometry remains deterministic and isolated."""

from __future__ import annotations

import numpy as np

from source import build_vmf_document
from source.smoke import add_smoke_enclosure

from .fixtures.source import field_from_function, phase7_settings, phase7_state


def test_smoke_enclosure_adds_six_non_displacement_solids_without_changing_terrain() -> None:
    heightfield = field_from_function()
    terrain_document = build_vmf_document(phase7_state(), heightfield, phase7_settings(tiles_x=2, tiles_y=2))
    enclosed = add_smoke_enclosure(terrain_document, heightfield)

    assert enclosed.world.solids[:4] == terrain_document.world.solids
    assert len(enclosed.world.solids) == 10
    assert all(side.displacement is None for solid in enclosed.world.solids[4:] for side in solid.sides)
    assert all(side.material == "tools/toolsskybox" for solid in enclosed.world.solids[4:] for side in solid.sides)
    ids = [enclosed.world.vmf_id]
    for solid in enclosed.world.solids:
        ids.append(solid.vmf_id)
        ids.extend(side.vmf_id for side in solid.sides)
    assert ids == list(range(1, len(ids) + 1))
    assert not heightfield.values.flags.writeable
    assert np.array_equal(heightfield.values, field_from_function().values)
