//! `cargo xtask dist`: the folder that is shipped, with both programs and all license texts.

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::ffi::OsString;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use serde_json::Value;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DistOptions {
    /// Compiler target triple; the own platform when missing.
    pub target: Option<String>,
}

const APP: &str = "omni-app";
const PROGRAMS: [&str; 2] = ["mapire", "mapire-cli"];

pub fn run_dist(root: &Path, options: &DistOptions) -> Result<(), String> {
    let mut build = vec!["build", "--release", "--locked", "-p", APP, "--bins"];
    if let Some(target) = &options.target {
        build.extend(["--target", target]);
    }
    let status = cargo(root)
        .args(&build)
        .env("CARGO_ENCODED_RUSTFLAGS", rustflags(root))
        .status();
    let status = status.map_err(|err| format!("start cargo: {err}"))?;
    if !status.success() {
        return Err("the release build failed".to_owned());
    }

    let mut query = vec!["metadata", "--format-version", "1", "--locked"];
    if let Some(target) = &options.target {
        query.extend(["--filter-platform", target]);
    }
    let output = cargo(root).args(&query).output();
    let output = output.map_err(|err| format!("start cargo metadata: {err}"))?;
    if !output.status.success() {
        return Err(String::from_utf8_lossy(&output.stderr).into_owned());
    }
    let metadata: Value =
        serde_json::from_slice(&output.stdout).map_err(|err| format!("cargo metadata: {err}"))?;

    let windows = match &options.target {
        Some(target) => target.contains("windows"),
        None => cfg!(windows),
    };
    let target_dir = PathBuf::from(text(&metadata, "target_directory"));
    let built = match &options.target {
        Some(target) => target_dir.join(target).join("release"),
        None => target_dir.join("release"),
    };
    let version = app_package(&metadata)
        .map(|p| text(p, "version").to_owned())
        .ok_or("omni-app is missing in cargo metadata")?;
    let system = if windows { "windows" } else { "linux" };
    let out = target_dir
        .join("dist")
        .join(format!("Mapire-{version}-{system}-x64"));
    if out.exists() {
        fs::remove_dir_all(&out).map_err(|err| format!("clear {}: {err}", out.display()))?;
    }
    fs::create_dir_all(&out).map_err(|err| format!("create {}: {err}", out.display()))?;

    for program in PROGRAMS {
        let file = format!("{program}{}", if windows { ".exe" } else { "" });
        reject_private_paths(&built.join(&file))?;
        copy(&built.join(&file), &out.join(&file))?;
    }
    copy(&root.join("../LICENSE"), &out.join("LICENSE.txt"))?;
    copy(&root.join("packaging/README.txt"), &out.join("README.txt"))?;
    let licenses = third_party_licenses(&metadata);
    fs::write(out.join("THIRD-PARTY-LICENSES.txt"), licenses)
        .map_err(|err| format!("write licenses: {err}"))?;
    println!("{}", out.display());
    Ok(())
}

/// Rust writes the paths of all source files into the program for its error messages. They would
/// contain the user name of whoever builds the release, so they are replaced by neutral ones.
fn rustflags(root: &Path) -> OsString {
    let repository = root.parent().unwrap_or(root);
    let mut places = vec![(repository.to_path_buf(), "omni-source")];
    if let Some(home) = home_dir() {
        places.push((home.join(".cargo"), "cargo"));
        places.push((home.join(".rustup"), "rustup"));
    }
    if let Some(cargo_home) = env::var_os("CARGO_HOME") {
        places.push((PathBuf::from(cargo_home), "cargo"));
    }
    let mut flags = env::var_os("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    for (from, to) in places {
        if !flags.is_empty() {
            flags.push("\u{1f}");
        }
        flags.push("--remap-path-prefix=");
        flags.push(from);
        flags.push("=");
        flags.push(to);
    }
    flags
}

fn home_dir() -> Option<PathBuf> {
    ["HOME", "USERPROFILE"]
        .into_iter()
        .filter_map(env::var_os)
        .map(PathBuf::from)
        .find(|p| p.components().count() > 1)
}

fn reject_private_paths(program: &Path) -> Result<(), String> {
    let Some(home) = home_dir() else {
        return Ok(());
    };
    let bytes = fs::read(program).map_err(|err| format!("read {}: {err}", program.display()))?;
    if contains(&bytes, home.to_string_lossy().as_bytes()) {
        return Err(format!(
            "{} contains the path of your home folder; do not publish it",
            program.display()
        ));
    }
    Ok(())
}

fn contains(bytes: &[u8], wanted: &[u8]) -> bool {
    !wanted.is_empty() && bytes.windows(wanted.len()).any(|w| w == wanted)
}

fn cargo(root: &Path) -> Command {
    let program = env::var_os("CARGO").unwrap_or_else(|| "cargo".into());
    let mut command = Command::new(program);
    command.current_dir(root);
    command
}

fn copy(from: &Path, to: &Path) -> Result<(), String> {
    fs::copy(from, to)
        .map(|_| ())
        .map_err(|err| format!("copy {}: {err}", from.display()))
}

fn text<'a>(value: &'a Value, key: &str) -> &'a str {
    value[key].as_str().unwrap_or_default()
}

fn list<'a>(value: &'a Value, key: &str) -> &'a [Value] {
    value[key].as_array().map_or(&[], Vec::as_slice)
}

fn app_package(metadata: &Value) -> Option<&Value> {
    let mut packages = list(metadata, "packages").iter();
    packages.find(|p| text(p, "name") == APP)
}

/// Ids of all packages that end up in the programs: no test and no build dependencies.
pub(crate) fn shipped_packages(metadata: &Value) -> BTreeSet<String> {
    let nodes: BTreeMap<&str, &Value> = list(&metadata["resolve"], "nodes")
        .iter()
        .map(|n| (text(n, "id"), n))
        .collect();
    let start = app_package(metadata).map(|p| text(p, "id"));
    let mut open: Vec<&str> = start.into_iter().collect();
    let mut found = BTreeSet::new();
    while let Some(id) = open.pop() {
        if !found.insert(id.to_owned()) {
            continue;
        }
        let deps = nodes.get(id).map_or(&[][..], |n| list(n, "deps"));
        let shipped = deps
            .iter()
            .filter(|d| list(d, "dep_kinds").iter().any(|k| k["kind"].is_null()));
        open.extend(shipped.map(|d| text(d, "pkg")));
    }
    found
}

/// All used libraries with their license, followed by every license text once.
pub(crate) fn third_party_licenses(metadata: &Value) -> String {
    let shipped = shipped_packages(metadata);
    let mut index =
        String::from("Mapire uses these libraries. The texts of their licenses follow below.\n\n");
    let mut texts: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for package in list(metadata, "packages") {
        // Packages without a source are the crates of the editor itself.
        if !shipped.contains(text(package, "id")) || package["source"].is_null() {
            continue;
        }
        let name = format!("{} {}", text(package, "name"), text(package, "version"));
        let license = package["license"].as_str().unwrap_or("see text");
        index.push_str(&format!("{name}: {license}\n"));
        if let Some(folder) = Path::new(text(package, "manifest_path")).parent() {
            for body in license_texts(folder) {
                texts.entry(body).or_default().push(name.clone());
            }
        }
    }
    let line = "-".repeat(96);
    for (body, users) in texts {
        index.push_str(&format!(
            "\n{line}\n{}\n{line}\n\n{body}\n",
            users.join(", ")
        ));
    }
    index
}

fn license_texts(folder: &Path) -> Vec<String> {
    const NAMES: [&str; 7] = [
        "license",
        "licence",
        "copying",
        "notice",
        "unlicense",
        "ofl",
        "ufl",
    ];
    let mut files = Vec::new();
    // Fonts keep their license beside the font files.
    for place in [folder.to_path_buf(), folder.join("fonts")] {
        let entries = fs::read_dir(place).into_iter().flatten().flatten();
        files.extend(entries.map(|e| e.path()).filter(|path| {
            let name = path.file_name().unwrap_or_default().to_string_lossy();
            let name = name.to_ascii_lowercase();
            path.is_file() && NAMES.iter().any(|n| name.starts_with(n)) && !name.ends_with(".rs")
        }));
    }
    files.sort();
    let read = files.iter().filter_map(|f| fs::read(f).ok());
    read.map(|b| String::from_utf8_lossy(&b).replace("\r\n", "\n"))
        .map(|t| t.trim().to_owned())
        .filter(|t| !t.is_empty())
        .collect()
}

pub fn parse_dist_args(args: &[String]) -> Result<Option<DistOptions>, String> {
    let mut options = DistOptions::default();
    let mut args = args.iter();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "-h" | "--help" => return Ok(None),
            "--target" => {
                let target = args.next().filter(|t| !t.trim().is_empty());
                let target = target.ok_or("missing target triple after `--target`")?;
                options.target = Some(target.clone());
            }
            other => return Err(format!("unknown flag for `dist`: `{other}`")),
        }
    }
    Ok(Some(options))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn licenses_list_shipped_libraries_only() {
        let folder = env::temp_dir().join(format!("omni_dist_{}", std::process::id()));
        fs::create_dir_all(&folder).unwrap();
        fs::write(folder.join("LICENSE-MIT"), "MIT text\r\n").unwrap();
        let manifest = folder.join("Cargo.toml");
        let package = |name: &str, source: Value| {
            serde_json::json!({"name": name, "version": "1.0.0", "id": name, "source": source,
                "license": "MIT", "manifest_path": manifest})
        };
        let dep = |name: &str, kind: Value| serde_json::json!({"pkg": name, "dep_kinds": [{"kind": kind}]});
        let metadata = serde_json::json!({
            "packages": [package(APP, Value::Null), package("used", "registry".into()),
                package("deeper", "registry".into()), package("tests", "registry".into())],
            "resolve": {"nodes": [
                {"id": APP, "deps": [dep("used", Value::Null), dep("tests", "dev".into())]},
                {"id": "used", "deps": [dep("deeper", Value::Null)]},
            ]},
        });
        let result = third_party_licenses(&metadata);
        fs::remove_dir_all(&folder).unwrap();
        assert!(result.contains("used 1.0.0: MIT") && result.contains("deeper 1.0.0: MIT"));
        assert!(!result.contains("tests 1.0.0") && !result.contains("omni-app"));
        assert_eq!(result.matches("MIT text").count(), 1, "every text once");
        assert!(result.contains("used 1.0.0, deeper 1.0.0"));
    }

    #[test]
    fn home_folder_stays_out_of_the_program() {
        let flags = rustflags(Path::new("/work/repo/omni"))
            .into_string()
            .unwrap();
        assert!(flags.contains("--remap-path-prefix=/work/repo=omni-source"));
        if let Some(home) = home_dir() {
            let cargo = format!("{}=cargo", home.join(".cargo").display());
            assert!(flags.contains(&cargo), "{flags}");
        }
        assert!(contains(b"xx/home/user/y", b"/home/user") && !contains(b"xx", b"/home"));
    }

    #[test]
    fn arguments() {
        let parse = |args: &[&str]| {
            parse_dist_args(&args.iter().map(|a| (*a).to_owned()).collect::<Vec<_>>())
        };
        assert_eq!(parse(&[]), Ok(Some(DistOptions::default())));
        let target = Some("x86_64-pc-windows-gnu".to_owned());
        assert_eq!(
            parse(&["--target", "x86_64-pc-windows-gnu"]),
            Ok(Some(DistOptions { target }))
        );
        assert!(parse(&["--target"]).is_err() && parse(&["--fast"]).is_err());
        assert_eq!(parse(&["--help"]), Ok(None));
    }
}
