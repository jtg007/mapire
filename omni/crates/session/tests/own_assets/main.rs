// Tests of a project's own models and materials. They watch the process-wide list of own assets,
// which every opened or saved project replaces, so they run in a process of their own.

pub(crate) static CATALOG_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

mod paket_71a_session;
mod paket_71b_session;
