use std::path::PathBuf;

use interprocess::local_socket::ListenerOptions;

use crate::error::McpBridgeError;

#[cfg(unix)]
pub fn default_runtime_dir() -> Result<PathBuf, McpBridgeError> {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;

    let uid = current_uid();
    let base = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join(format!("omni-{uid}"));
    fs::create_dir_all(&dir)?;
    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700))?;
    Ok(dir)
}

#[cfg(unix)]
pub fn configure_listener_security(
    options: ListenerOptions<'_>,
) -> Result<ListenerOptions<'_>, McpBridgeError> {
    use interprocess::os::unix::local_socket::ListenerOptionsExt;
    Ok(options.mode(0o600))
}

#[cfg(unix)]
pub fn enforce_socket_permissions(endpoint: &str) -> Result<(), McpBridgeError> {
    use std::fs;
    use std::os::unix::fs::PermissionsExt;
    use std::path::Path;

    let path = Path::new(endpoint);
    if path.exists() {
        fs::set_permissions(path, fs::Permissions::from_mode(0o600))?;
    }
    Ok(())
}

#[cfg(unix)]
fn current_uid() -> u32 {
    unsafe extern "C" {
        fn geteuid() -> u32;
    }
    // SAFETY: POSIX `geteuid()` is thread-safe, takes no pointers, and cannot fail.
    unsafe { geteuid() }
}

#[cfg(windows)]
pub fn default_runtime_dir() -> Result<PathBuf, McpBridgeError> {
    use std::fs;

    let base = std::env::var_os("LOCALAPPDATA")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    let dir = base.join("omni").join("ipc");
    fs::create_dir_all(&dir)?;
    Ok(dir)
}

#[cfg(windows)]
pub fn configure_listener_security(
    options: ListenerOptions<'_>,
) -> Result<ListenerOptions<'_>, McpBridgeError> {
    use interprocess::os::windows::local_socket::ListenerOptionsExt;

    let sd = current_user_only_security_descriptor()
        .map_err(|e| McpBridgeError::Ipc(format!("build current-user Windows pipe DACL: {e}")))?;
    Ok(options.security_descriptor(sd))
}

#[cfg(windows)]
pub fn enforce_socket_permissions(_endpoint: &str) -> Result<(), McpBridgeError> {
    Ok(())
}

/// Builds an explicit Windows `SecurityDescriptor` granting access ONLY to the current owner
/// (`OW`) and `SYSTEM` (`SY`), with protected DACL (`D:P`) so no other local user can read
/// or connect to the named pipe (`BAUPLAN.md` §5 Sicherheit).
#[cfg(windows)]
fn current_user_only_security_descriptor()
-> std::io::Result<interprocess::os::windows::security_descriptor::SecurityDescriptor> {
    use std::ffi::c_void;
    use std::io;
    use std::ptr;

    use interprocess::os::windows::security_descriptor::{
        AsSecurityDescriptorExt, BorrowedSecurityDescriptor,
    };

    const SDDL_REVISION_1: u32 = 1;
    // Protected DACL: Generic All for Owner Rights (current user) and LocalSystem only.
    const CURRENT_USER_SDDL: &str = "D:P(A;;GA;;;OW)(A;;GA;;;SY)";

    #[link(name = "advapi32")]
    unsafe extern "system" {
        fn ConvertStringSecurityDescriptorToSecurityDescriptorW(
            string_security_descriptor: *const u16,
            string_sd_revision: u32,
            security_descriptor: *mut *mut c_void,
            security_descriptor_size: *mut u32,
        ) -> i32;
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LocalFree(hmem: *mut c_void) -> *mut c_void;
    }

    let wide_sddl: Vec<u16> = CURRENT_USER_SDDL
        .encode_utf16()
        .chain(std::iter::once(0))
        .collect();
    let mut raw_sd: *mut c_void = ptr::null_mut();

    // SAFETY: `wide_sddl` is a valid null-terminated UTF-16 string and `raw_sd` is a valid out pointer.
    let ok = unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            wide_sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut raw_sd,
            ptr::null_mut(),
        )
    };
    if ok == 0 || raw_sd.is_null() {
        return Err(io::Error::last_os_error());
    }

    // SAFETY: `raw_sd` is a valid self-relative security descriptor allocated by Windows;
    // `to_owned_sd()` clones it into an absolute owned `SecurityDescriptor`, then we free `raw_sd`.
    let owned = unsafe { BorrowedSecurityDescriptor::from_ptr(raw_sd) }.to_owned_sd();
    unsafe {
        LocalFree(raw_sd);
    }
    owned
}
