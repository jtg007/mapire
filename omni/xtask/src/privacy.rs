//! Privacy guard: no developer-specific home or mount paths may ship in the repository.

use std::fs;
use std::path::{Path, PathBuf};

use crate::lines::display_relative_path;

const TEXT_EXTENSIONS: &[&str] = &[
    "rs", "toml", "md", "json", "jsonl", "yml", "yaml", "sh", "ps1", "bat", "txt", "vmf", "iss",
    "desktop", "wgsl", "html", "xml", "cfg", "fgd",
];
const PRIVATE_ROOTS: &[&str] = &[
    "/home/",
    "/Users/",
    "/run/media/",
    "\\Users\\",
    "\\\\Users\\\\",
];
/// Generic account names that are obviously placeholders in docs and fixtures.
const PLACEHOLDER_USERS: &[&str] = &["user", "runner", "public", "name", "you"];

/// Scans every text file below `workspace_root` and reports `file:line` for each private path.
pub fn check_workspace(workspace_root: &Path) -> Vec<String> {
    let mut files = Vec::new();
    let mut errors = Vec::new();
    collect_text_files(workspace_root, &mut files, &mut errors);
    files.sort();
    for path in files {
        let rel = display_relative_path(workspace_root, &path);
        // Binary or legacy-encoded fixtures are skipped on purpose.
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        for (line, found) in find_private_paths(&text) {
            errors.push(format!(
                "{rel}:{line}: private machine path `{found}` (use automatic discovery, an \
                 environment variable or a `/home/user/` placeholder)"
            ));
        }
    }
    errors
}

/// Returns `(1-based line, matched prefix)` for each non-placeholder personal path in `text`.
pub fn find_private_paths(text: &str) -> Vec<(usize, String)> {
    let mut out = Vec::new();
    for (idx, line) in text.lines().enumerate() {
        for root in PRIVATE_ROOTS {
            for (pos, _) in line.match_indices(root) {
                let account: String = line[pos + root.len()..]
                    .chars()
                    .take_while(|c| c.is_alphanumeric() || matches!(c, '_' | '-' | '.'))
                    .collect();
                if !account.is_empty()
                    && !PLACEHOLDER_USERS.contains(&account.to_ascii_lowercase().as_str())
                {
                    out.push((idx + 1, format!("{root}{account}")));
                }
            }
        }
    }
    out
}

fn collect_text_files(dir: &Path, out: &mut Vec<PathBuf>, errors: &mut Vec<String>) {
    let entries = match fs::read_dir(dir) {
        Ok(entries) => entries,
        Err(err) => {
            errors.push(format!(
                "failed to read directory `{}`: {err}",
                dir.display()
            ));
            return;
        }
    };
    for path in entries.flatten().map(|entry| entry.path()) {
        let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
        if path.is_dir() {
            if name != "target" && name != ".git" && name != ".local" {
                collect_text_files(&path, out, errors);
            }
        } else if path
            .extension()
            .and_then(|ext| ext.to_str())
            .is_some_and(|ext| TEXT_EXTENSIONS.contains(&ext.to_ascii_lowercase().as_str()))
        {
            out.push(path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reports_personal_paths_but_accepts_placeholders() {
        let account = "somebody";
        let linux = format!("let p = \"/home/{account}/maps\";\nok(\"/home/user/maps\")");
        assert_eq!(
            find_private_paths(&linux),
            vec![(1, format!("/home/{account}"))]
        );
        let windows = format!("x\nC:\\Users\\{account}\\maps");
        assert_eq!(find_private_paths(&windows).len(), 1);
        assert!(find_private_paths("join(\"home\") /home/ /home/<name>/ https://a/b").is_empty());
    }
}
