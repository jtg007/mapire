# Empires Game Data

Authoritative Empires 2.39 data files embedded and validated across `omni`:

- `starter.toml`: Sealed `8192×8192×2048 HU` starter arena, Hard Source Engine atmosphere defaults (`farz = 65536`, `fogenable = 1`, `spawnflags = 1`), and `REQUIRED_ENTITY_COUNTS`.
- `banned_models.toml`: Audited broken static-prop substrings (`lighttree04a..c`, `palms/palm01..04.mdl`, `imp_crateammo`, etc.), `rockcliff_cluster*` skin-0 `$ssbump` ban, and mandatory foliage VRAD flags (`disableselfshadowing = 1`, `ignorenormals = 1`).
- `essential_fields.toml`: Curated `<= 5`-control Essential Card property lists per Source / Empires FGD class.
