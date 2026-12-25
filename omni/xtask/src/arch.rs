use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::Deserialize;

use crate::fs_guard;
use crate::hygiene;
use crate::lines::display_relative_path;

#[derive(Debug, Clone, Copy)]
struct CrateRule {
    package: &'static str,
    dir: &'static str,
    allowed_deps: &'static [&'static str],
    forbid_std_fs: bool,
}

const ARCHITECTURE_RULES: &[CrateRule] = &[
    CrateRule {
        package: "omni-map",
        dir: "map",
        allowed_deps: &[],
        forbid_std_fs: true,
    },
    CrateRule {
        package: "omni-commands",
        dir: "commands",
        allowed_deps: &["omni-map"],
        forbid_std_fs: true,
    },
    CrateRule {
        package: "omni-source",
        dir: "source",
        allowed_deps: &["omni-map"],
        forbid_std_fs: false,
    },
    CrateRule {
        package: "omni-checks",
        dir: "checks",
        allowed_deps: &["omni-map"],
        forbid_std_fs: true,
    },
    CrateRule {
        package: "omni-logic",
        dir: "logic",
        allowed_deps: &["omni-map"],
        forbid_std_fs: true,
    },
    CrateRule {
        package: "omni-terrain",
        dir: "terrain",
        allowed_deps: &["omni-map"],
        forbid_std_fs: true,
    },
    CrateRule {
        package: "omni-session",
        dir: "session",
        allowed_deps: &[
            "omni-map",
            "omni-commands",
            "omni-source",
            "omni-checks",
            "omni-logic",
            "omni-terrain",
        ],
        forbid_std_fs: false,
    },
    CrateRule {
        package: "omni-mcp",
        dir: "mcp",
        allowed_deps: &["omni-session"],
        forbid_std_fs: false,
    },
    CrateRule {
        package: "omni-view",
        dir: "view",
        allowed_deps: &["omni-map"],
        forbid_std_fs: false,
    },
    CrateRule {
        package: "omni-app",
        dir: "app",
        allowed_deps: &["omni-session", "omni-view", "omni-mcp"],
        forbid_std_fs: false,
    },
];

#[derive(Debug, Deserialize)]
struct CrateManifest {
    package: PackageSection,
    #[serde(default)]
    dependencies: BTreeMap<String, DependencySpec>,
    #[serde(default, rename = "dev-dependencies")]
    dev_dependencies: BTreeMap<String, DependencySpec>,
    #[serde(default, rename = "build-dependencies")]
    build_dependencies: BTreeMap<String, DependencySpec>,
    #[serde(default)]
    target: BTreeMap<String, TargetDeps>,
}

#[derive(Debug, Deserialize)]
struct PackageSection {
    name: String,
}

#[derive(Debug, Deserialize)]
struct TargetDeps {
    #[serde(default)]
    dependencies: BTreeMap<String, DependencySpec>,
    #[serde(default, rename = "dev-dependencies")]
    dev_dependencies: BTreeMap<String, DependencySpec>,
    #[serde(default, rename = "build-dependencies")]
    build_dependencies: BTreeMap<String, DependencySpec>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum DependencySpec {
    Simple(#[allow(dead_code)] String),
    Detailed(DetailedDependency),
}

#[derive(Debug, Deserialize)]
struct DetailedDependency {
    package: Option<String>,
}

impl DependencySpec {
    fn actual_package<'a>(&'a self, dep_key: &'a str) -> &'a str {
        match self {
            Self::Simple(_) => dep_key,
            Self::Detailed(detail) => detail.package.as_deref().unwrap_or(dep_key),
        }
    }
}

struct DiscoveredCrate {
    dir_name: String,
    crate_dir: PathBuf,
    manifest_rel: String,
    manifest: CrateManifest,
}

pub fn check_workspace(workspace_root: &Path) -> Result<usize, Vec<String>> {
    let crates_root = workspace_root.join("crates");
    if !crates_root.is_dir() {
        return Err(vec![format!(
            "missing crates directory `{}`",
            crates_root.display()
        )]);
    }

    let mut errors = Vec::new();
    let discovered = discover_crates(workspace_root, &crates_root, &mut errors);

    let known_names: BTreeSet<String> = discovered
        .iter()
        .map(|item| item.manifest.package.name.clone())
        .collect();

    for item in &discovered {
        let pkg_name = item.manifest.package.name.as_str();
        let Some(rule) = find_rule(pkg_name) else {
            errors.push(format!(
                "{}: unknown crate `{pkg_name}` in `crates/{}` — \
                 register new areas in `omni/BAUPLAN.md` section 3 and `omni/xtask/src/arch.rs`",
                item.manifest_rel, item.dir_name
            ));
            continue;
        };

        if item.dir_name != rule.dir {
            errors.push(format!(
                "{}: crate `{pkg_name}` must live in `crates/{}`, found `crates/{}` \
                 (see `omni/BAUPLAN.md` section 3)",
                item.manifest_rel, rule.dir, item.dir_name
            ));
        }

        check_manifest_deps(item, rule, &known_names, &mut errors);

        if rule.forbid_std_fs {
            errors.extend(fs_guard::check_no_std_fs(
                workspace_root,
                &item.crate_dir,
                pkg_name,
            ));
        }

        errors.extend(hygiene::check_crate_hygiene(
            workspace_root,
            &item.crate_dir,
            pkg_name,
        ));
    }
    errors.extend(crate::privacy::check_workspace(workspace_root));

    if errors.is_empty() {
        Ok(discovered.len())
    } else {
        Err(errors)
    }
}

fn discover_crates(
    workspace_root: &Path,
    crates_root: &Path,
    errors: &mut Vec<String>,
) -> Vec<DiscoveredCrate> {
    let entries = match fs::read_dir(crates_root) {
        Ok(entries) => entries,
        Err(err) => {
            errors.push(format!("failed to read `{}`: {err}", crates_root.display()));
            return Vec::new();
        }
    };

    let mut dirs = Vec::new();
    for entry in entries {
        match entry {
            Ok(entry) => dirs.push(entry.path()),
            Err(err) => errors.push(format!("failed to read crates directory entry: {err}")),
        }
    }
    dirs.sort();

    let mut discovered = Vec::new();
    for path in dirs {
        if !path.is_dir() {
            continue;
        }
        let Some(dir_name) = path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if dir_name.starts_with('.') {
            continue;
        }

        let manifest_path = path.join("Cargo.toml");
        let manifest_rel = display_relative_path(workspace_root, &manifest_path);
        if !manifest_path.is_file() {
            errors.push(format!(
                "crates/{dir_name}: missing `Cargo.toml` (every directory under `crates/` must be a registered area from `omni/BAUPLAN.md` section 3)"
            ));
            continue;
        }

        let content = match fs::read_to_string(&manifest_path) {
            Ok(content) => content,
            Err(err) => {
                errors.push(format!("failed to read `{manifest_rel}`: {err}"));
                continue;
            }
        };

        match toml::from_str::<CrateManifest>(&content) {
            Ok(manifest) => discovered.push(DiscoveredCrate {
                dir_name: dir_name.to_owned(),
                crate_dir: path,
                manifest_rel,
                manifest,
            }),
            Err(err) => errors.push(format!("failed to parse `{manifest_rel}`: {err}")),
        }
    }

    discovered
}

fn find_rule(package_name: &str) -> Option<CrateRule> {
    ARCHITECTURE_RULES
        .iter()
        .copied()
        .find(|rule| rule.package == package_name)
}

fn check_manifest_deps(
    item: &DiscoveredCrate,
    rule: CrateRule,
    known_names: &BTreeSet<String>,
    errors: &mut Vec<String>,
) {
    let sections = [
        ("dependencies", &item.manifest.dependencies),
        ("dev-dependencies", &item.manifest.dev_dependencies),
        ("build-dependencies", &item.manifest.build_dependencies),
    ];

    for (section, table) in sections {
        check_dep_table(item, rule, section, table, known_names, errors);
    }

    for (target_cfg, target_deps) in &item.manifest.target {
        let target_sections = [
            (
                format!("target.{target_cfg}.dependencies"),
                &target_deps.dependencies,
            ),
            (
                format!("target.{target_cfg}.dev-dependencies"),
                &target_deps.dev_dependencies,
            ),
            (
                format!("target.{target_cfg}.build-dependencies"),
                &target_deps.build_dependencies,
            ),
        ];

        for (section, table) in target_sections {
            check_dep_table(item, rule, &section, table, known_names, errors);
        }
    }
}

fn check_dep_table(
    item: &DiscoveredCrate,
    rule: CrateRule,
    section: &str,
    table: &BTreeMap<String, DependencySpec>,
    known_names: &BTreeSet<String>,
    errors: &mut Vec<String>,
) {
    let pkg_name = item.manifest.package.name.as_str();
    for (dep_key, spec) in table {
        let actual_pkg = spec.actual_package(dep_key);
        if actual_pkg == pkg_name {
            continue;
        }
        if !is_workspace_crate(actual_pkg, known_names) {
            continue;
        }
        if !rule.allowed_deps.contains(&actual_pkg) {
            let allowed = if rule.allowed_deps.is_empty() {
                "none".to_owned()
            } else {
                rule.allowed_deps.join(", ")
            };
            let alias_note = if actual_pkg != dep_key {
                format!(" (aliased as `{dep_key}`)")
            } else {
                String::new()
            };
            errors.push(format!(
                "{} [{section}]: forbidden workspace dependency `{pkg_name}` -> `{actual_pkg}`{alias_note}; \
                 allowed internal deps for `{pkg_name}`: [{allowed}] (see `omni/BAUPLAN.md` section 3)",
                item.manifest_rel
            ));
        }
    }
}

fn is_workspace_crate(package_name: &str, known_names: &BTreeSet<String>) -> bool {
    package_name.starts_with("omni-")
        || package_name == "xtask"
        || known_names.contains(package_name)
}
