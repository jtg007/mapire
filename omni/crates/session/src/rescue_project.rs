//! One step from a compiled `.bsp` to an editable, repaired project of its own.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use omni_commands::{BspRescueCmd, Command};
use omni_map::{BspRescueOptions, BspRescueReport, PhyModelHulls};
use omni_source::{
    BspDecompileOptions, BspDecompileStats, copy_addon, decompile_bsp_to_vmf, read_bsp_details,
    sanitize_map_name,
};

use crate::rescue_foreign::fit_for_empires;
use crate::rescue_grass::restore_grass;
use crate::rescue_leaks::try_compiler;
use crate::rescue_rebase_73_ops::{analyze_bsp_rescue_offlock, prepare_bsp_rescue_offlock};
use crate::rescue_source::{open_source_file, split_map_name};
use crate::session::Session;

/// What [`rescue_bsp_to_project`] found, repaired and left over.
#[derive(Debug, Clone)]
pub struct BspRescueOutcome {
    pub project_dir: PathBuf,
    pub stats: BspDecompileStats,
    pub warnings: Vec<String>,
    /// The other maps of the same file, each as `file#name`.
    pub other_maps: Vec<PathBuf>,
    pub compiler: CompilerTrial,
    /// Damage of the compiled map before the repair.
    pub before: BspRescueReport,
    /// What is still wrong with the restored map itself.
    pub after: BspRescueReport,
    /// Shapes of the props, for further repairs.
    pub phy_hulls: BTreeMap<String, PhyModelHulls>,
}

/// What the compiler of the game says about the restored map.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompilerTrial {
    /// The map builds. `closed_gaps` hairline gaps between walls had to be closed for that.
    Builds {
        closed_gaps: usize,
    },
    Leaks,
    Fails,
    /// The game or its tools are not on this computer.
    NotTried,
}

/// What a rescue does. By default everything that leaves the look and the play of the map alone.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BspRescueChoices {
    pub decompile: BspDecompileOptions,
    pub repair: BspRescueOptions,
    pub restore_grass: bool,
    pub close_gaps: bool,
    /// Sets maps of other Source games up for Empires; maps made for Empires stay as they are.
    pub fit_for_empires: bool,
    /// Makes a full Empires match of such maps, with more flags, cover, sound and commanders.
    pub build_up: bool,
}

impl Default for BspRescueChoices {
    fn default() -> Self {
        Self {
            decompile: BspDecompileOptions::default(),
            // Fine terrain has worked in the game for years, so it stays; making it coarser would
            // let trees float and rocks sink in.
            repair: BspRescueOptions {
                downsample_power4: false,
                ..BspRescueOptions::default()
            },
            restore_grass: true,
            close_gaps: true,
            fit_for_empires: true,
            build_up: true,
        }
    }
}

/// A free project folder for the map `bsp_path`: `Mapire/<map>_r1.mapire` in the documents of the
/// user. The new number keeps a rebuilt map from replacing the original in the game.
pub fn default_rescue_dir(bsp_path: &Path) -> Option<PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    let home = PathBuf::from(home);
    let mut places = ["Documents", "Dokumente"].iter().map(|d| home.join(d));
    let base = places.find(|d| d.is_dir()).unwrap_or(home).join("Mapire");
    let (file, name) = split_map_name(bsp_path);
    let stem = sanitize_map_name(name.or_else(|| file.file_stem()?.to_str())?);
    let mut names = (1..1000).map(|n| base.join(format!("{stem}_r{n}.mapire")));
    names.find(|dir| !dir.exists())
}

/// Turns the map `bsp_path` into the new project `project_dir`, with everything it brings along,
/// and repairs what compiling and restoring damaged. The file is only read. If it has several
/// maps, `file#name` picks one.
pub fn rescue_bsp_to_project(
    bsp_path: &Path,
    project_dir: &Path,
    choices: &BspRescueChoices,
) -> Result<(Session, BspRescueOutcome), String> {
    let repair = &choices.repair;
    if project_dir.join("map.toml").exists() {
        return Err(format!(
            "`{}` is a project already; choose a new folder",
            project_dir.display()
        ));
    }
    let source = open_source_file(bsp_path, project_dir)?;
    let (bsp_path, mut warnings) = (&source.bsp, source.notes.clone());
    let stem = bsp_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("map");
    let vmf_path = project_dir.join(format!("{stem}_decompiled.vmf"));
    std::fs::create_dir_all(project_dir)
        .map_err(|e| format!("cannot create `{}`: {e}", project_dir.display()))?;
    let restored = decompile_bsp_to_vmf(bsp_path, &vmf_path, &choices.decompile)
        .map_err(|e| format!("`{}` cannot be restored: {e}", bsp_path.display()))?;
    let walls = &restored.stats;
    if walls.world_brushes + walls.detail_brushes + walls.displacements == 0 {
        return Err(format!(
            "`{}` is too badly damaged: nothing of its walls and ground is left",
            bsp_path.display()
        ));
    }
    let mut session = Session::import_vmf_into(&vmf_path, project_dir)
        .map_err(|e| format!("cannot open the restored map: {e}"))?;

    warnings.extend(restored.warnings);
    if let Some(addon) = &source.addon
        && choices.decompile.extract_pakfile_assets
    {
        let root = session.asset_staging_root();
        let count = copy_addon(addon, &root).map_err(|e| e.to_string())?;
        if count > 0 {
            session.assets().register_custom_asset_root(root);
            warnings.push(format!(
                "{count} file(s) of the addon come along with the map."
            ));
        }
    }
    if choices.fit_for_empires {
        let hulls = analyze_bsp_rescue_offlock(session.map()).1;
        let looks = &restored.material_looks;
        let root = session.asset_staging_root();
        let assets = session.assets();
        let up = choices.build_up;
        let fitted = fit_for_empires(session.map(), assets, looks, &hulls, &root, up);
        if let Some((map, notes)) = fitted {
            session.replace_map(map);
            warnings.extend(notes);
        }
    }
    let (before, phy_hulls) = analyze_bsp_rescue_offlock(session.map());
    let mut after = before.clone();
    if !before.findings.is_empty() {
        let (origins, report) = prepare_bsp_rescue_offlock(session.map(), &phy_hulls, repair);
        let command = Command::ApplyBspRescue(Box::new(BspRescueCmd {
            options: *repair,
            phy_hulls: phy_hulls.clone(),
            precomputed_spawn_origins: Some(origins),
        }));
        session.apply(&[command]).map_err(|e| e.to_string())?;
        after = report;
    }
    if !repair.downsample_power4 {
        // Kept on purpose, so it is nothing that is left to do.
        after.findings.retain(|f| f.code != "power4_displacements");
    }
    if choices.restore_grass {
        warnings.extend(bring_back_grass(&mut session, bsp_path, stem)?);
    }
    session.save().map_err(|e| e.to_string())?;
    let (compiler, cures) = try_compiler(&mut session, choices.close_gaps)?;
    warnings.extend(cures);
    let outcome = BspRescueOutcome {
        project_dir: project_dir.to_path_buf(),
        stats: restored.stats,
        warnings,
        other_maps: source.other_maps.clone(),
        compiler,
        before,
        after,
        phy_hulls,
    };
    Ok((session, outcome))
}

fn bring_back_grass(
    session: &mut Session,
    bsp_path: &Path,
    stem: &str,
) -> Result<Option<String>, String> {
    let Ok(details) = read_bsp_details(bsp_path) else {
        return Ok(None);
    };
    let file_name = format!("detail_{stem}.vbsp");
    let root = session.asset_staging_root();
    let catalog = session.assets();
    let count = restore_grass(session.map(), &details, catalog, &root, &file_name)
        .map_err(|e| format!("cannot write `{file_name}`: {e}"))?;
    let Some(count) = count else {
        return Ok(None);
    };
    let list = Command::Set {
        target: "world".to_owned(),
        properties: BTreeMap::from([("detailvbsp".to_owned(), file_name)]),
        remove: Vec::new(),
    };
    session.apply(&[list]).map_err(|e| e.to_string())?;
    Ok((count > 0)
        .then(|| format!("The grass is measured on the old map and sown again ({count} pieces).")))
}
