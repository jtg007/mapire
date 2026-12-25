use std::fs;
use std::path::{Path, PathBuf};

pub const MAX_RUST_FILE_LINES: usize = 600;
pub const WARN_RUST_FILE_LINES: usize = 540;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineViolation {
    pub relative_path: String,
    pub line_count: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineCheckReport {
    pub file_count: usize,
    pub near_limit: Vec<LineViolation>,
}

#[cfg(test)]
pub fn check_workspace(workspace_root: &Path) -> Result<usize, Vec<String>> {
    check_workspace_report(workspace_root).map(|report| report.file_count)
}

pub fn check_workspace_report(workspace_root: &Path) -> Result<LineCheckReport, Vec<String>> {
    let mut files = Vec::new();
    let mut errors = Vec::new();

    for subdir in ["crates", "xtask"] {
        let root = workspace_root.join(subdir);
        if root.exists()
            && let Err(err) = collect_rust_files(&root, &mut files)
        {
            errors.push(err);
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    files.sort();
    let mut violations = Vec::new();
    let mut near_limit = Vec::new();

    for path in &files {
        let rel = display_relative_path(workspace_root, path);
        match fs::read_to_string(path) {
            Ok(content) => {
                let line_count = content.lines().count();
                if line_count > MAX_RUST_FILE_LINES {
                    violations.push(LineViolation {
                        relative_path: rel,
                        line_count,
                    });
                } else if line_count >= WARN_RUST_FILE_LINES {
                    near_limit.push(LineViolation {
                        relative_path: rel,
                        line_count,
                    });
                }
            }
            Err(err) => {
                errors.push(format!("failed to read `{rel}`: {err}"));
            }
        }
    }

    for violation in violations {
        errors.push(format!(
            "{}: {} lines (limit: {})",
            violation.relative_path, violation.line_count, MAX_RUST_FILE_LINES
        ));
    }

    near_limit.sort_by(|a, b| {
        b.line_count
            .cmp(&a.line_count)
            .then_with(|| a.relative_path.cmp(&b.relative_path))
    });

    if errors.is_empty() {
        Ok(LineCheckReport {
            file_count: files.len(),
            near_limit,
        })
    } else {
        Err(errors)
    }
}

pub fn collect_rust_files(dir: &Path, out: &mut Vec<PathBuf>) -> Result<(), String> {
    let entries = fs::read_dir(dir)
        .map_err(|err| format!("failed to read directory `{}`: {err}", dir.display()))?;

    let mut children = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|err| format!("failed to read entry in `{}`: {err}", dir.display()))?;
        children.push(entry.path());
    }
    children.sort();

    for path in children {
        if let Some(name) = path.file_name().and_then(|n| n.to_str())
            && (name.starts_with('.') || name == "target")
        {
            continue;
        }

        if path.is_dir() {
            collect_rust_files(&path, out)?;
        } else if path.extension().and_then(|ext| ext.to_str()) == Some("rs") {
            out.push(path);
        }
    }

    Ok(())
}

pub fn display_relative_path(base: &Path, path: &Path) -> String {
    let rel = path.strip_prefix(base).unwrap_or(path);
    rel.components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>()
        .join("/")
}
