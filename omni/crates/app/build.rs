//! Embeds the Mapire application icon (`packaging/windows/mapire.ico`) and PE `VERSIONINFO`
//! metadata directly into `mapire.exe` on Windows builds (both MSVC `rc.exe` and GNU `windres`),
//! using zero external crate dependencies and relative resource paths (zero private host paths).

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-changed=../../packaging/windows/mapire.ico");

    if env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("windows") {
        return;
    }

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let ico_src = manifest_dir.join("../../packaging/windows/mapire.ico");
    if !ico_src.is_file() {
        panic!("missing Windows icon asset: {}", ico_src.display());
    }

    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let ico_dst = out_dir.join("mapire.ico");
    fs::copy(&ico_src, &ico_dst).expect("copy mapire.ico into OUT_DIR");

    let rc_path = out_dir.join("mapire.rc");
    let rc_src = build_rc_script(env!("CARGO_PKG_VERSION"));
    fs::write(&rc_path, rc_src).expect("write mapire.rc");

    let target_env = env::var("CARGO_CFG_TARGET_ENV").unwrap_or_default();
    let is_release = env::var("PROFILE").as_deref() == Ok("release");
    let compiled = if target_env == "msvc" {
        compile_msvc_res(&out_dir, &rc_path)
    } else {
        compile_gnu_coff(&out_dir, &rc_path)
    };

    match compiled {
        Ok(artifact) => {
            println!("cargo::rustc-link-arg-bin=mapire={}", artifact.display());
        }
        Err(reason) if is_release || env::var_os("CI").is_some() => {
            panic!("failed to embed mapire.ico into mapire.exe: {reason}");
        }
        Err(reason) => {
            println!("cargo::warning=skipping Windows icon embed in dev build: {reason}");
        }
    }
}

/// Generates a header-free `.rc` resource script (works standalone with both `rc.exe` without
/// SDK `INCLUDE` paths and `x86_64-w64-mingw32-windres`).
fn build_rc_script(pkg_version: &str) -> String {
    let mut parts = pkg_version
        .split(['.', '-'])
        .filter_map(|p| p.parse::<u16>().ok());
    let major = parts.next().unwrap_or(3);
    let minor = parts.next().unwrap_or(0);
    let patch = parts.next().unwrap_or(0);
    format!(
        "1 ICON \"mapire.ico\"\n\
         1 VERSIONINFO\n\
         FILEVERSION {major},{minor},{patch},0\n\
         PRODUCTVERSION {major},{minor},{patch},0\n\
         FILEFLAGSMASK 0x3fL\n\
         FILEFLAGS 0x0L\n\
         FILEOS 0x40004L\n\
         FILETYPE 0x1L\n\
         FILESUBTYPE 0x0L\n\
         BEGIN\n\
           BLOCK \"StringFileInfo\"\n\
           BEGIN\n\
             BLOCK \"040904b0\"\n\
             BEGIN\n\
               VALUE \"CompanyName\", \"Mapire Contributors\\0\"\n\
               VALUE \"FileDescription\", \"Mapire - Source Engine Map Editor\\0\"\n\
               VALUE \"FileVersion\", \"{pkg_version}\\0\"\n\
               VALUE \"InternalName\", \"mapire\\0\"\n\
               VALUE \"OriginalFilename\", \"mapire.exe\\0\"\n\
               VALUE \"ProductName\", \"Mapire\\0\"\n\
               VALUE \"ProductVersion\", \"{pkg_version}\\0\"\n\
             END\n\
           END\n\
           BLOCK \"VarFileInfo\"\n\
           BEGIN\n\
             VALUE \"Translation\", 0x0409, 1200\n\
           END\n\
         END\n"
    )
}

fn format_output_diag(out: &std::process::Output) -> String {
    let stderr = String::from_utf8_lossy(&out.stderr).trim().to_owned();
    let stdout = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    match (stderr.is_empty(), stdout.is_empty()) {
        (false, false) => format!("{stderr} | {stdout}"),
        (false, true) => stderr,
        (true, false) => stdout,
        (true, true) => "(no output)".to_owned(),
    }
}

fn compile_gnu_coff(out_dir: &Path, rc_path: &Path) -> Result<PathBuf, String> {
    let obj_path = out_dir.join("mapire_icon.o");
    let tools = ["x86_64-w64-mingw32-windres", "windres", "llvm-windres"];
    let mut errors = Vec::new();
    for tool in tools {
        let res = Command::new(tool)
            .current_dir(out_dir)
            .args([
                "-O",
                "coff",
                "-F",
                "pe-x86-64",
                "-i",
                rc_path.file_name().unwrap().to_str().unwrap(),
                "-o",
                obj_path.file_name().unwrap().to_str().unwrap(),
            ])
            .output();
        match res {
            Ok(out) if out.status.success() && obj_path.is_file() => return Ok(obj_path),
            Ok(out) => errors.push(format!(
                "{tool} exited {}: {}",
                out.status,
                format_output_diag(&out)
            )),
            Err(_) => continue,
        }
    }
    if errors.is_empty() {
        Err(
            "no windres tool found (tried x86_64-w64-mingw32-windres, windres, llvm-windres)"
                .to_owned(),
        )
    } else {
        Err(errors.join("; "))
    }
}

fn compile_msvc_res(out_dir: &Path, rc_path: &Path) -> Result<PathBuf, String> {
    let res_path = out_dir.join("mapire_icon.res");
    let mut candidates: Vec<PathBuf> = vec![PathBuf::from("rc.exe")];
    candidates.extend(find_windows_kit_rc_exes());
    candidates.push(PathBuf::from("llvm-rc.exe"));

    let mut errors = Vec::new();
    for tool in candidates {
        let res = Command::new(&tool)
            .current_dir(out_dir)
            .args([
                "/nologo",
                "/fo",
                res_path.file_name().unwrap().to_str().unwrap(),
                rc_path.file_name().unwrap().to_str().unwrap(),
            ])
            .output();
        match res {
            Ok(out) if out.status.success() && res_path.is_file() => return Ok(res_path),
            Ok(out) => errors.push(format!(
                "{} exited {}: {}",
                tool.display(),
                out.status,
                format_output_diag(&out)
            )),
            Err(_) => continue,
        }
    }
    if errors.is_empty() {
        Err("rc.exe not found on PATH or in Windows Kits\\10\\bin".to_owned())
    } else {
        Err(errors.join("; "))
    }
}

fn find_windows_kit_rc_exes() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for var in ["ProgramFiles(x86)", "ProgramFiles"] {
        let Some(base) = env::var_os(var) else {
            continue;
        };
        let bin_root = PathBuf::from(base)
            .join("Windows Kits")
            .join("10")
            .join("bin");
        let Ok(entries) = fs::read_dir(&bin_root) else {
            continue;
        };
        let mut versions: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path().join("x64").join("rc.exe"))
            .filter(|p| p.is_file())
            .collect();
        versions.sort();
        versions.reverse();
        found.extend(versions);
        let direct = bin_root.join("x64").join("rc.exe");
        if direct.is_file() {
            found.push(direct);
        }
    }
    found
}
