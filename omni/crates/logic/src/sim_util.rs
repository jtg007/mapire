pub(crate) const EPS: f64 = 1e-6;

pub(crate) fn secs_to_us(secs: f64) -> u64 {
    if !secs.is_finite() || secs <= 0.0 {
        0
    } else {
        (secs * 1_000_000.0).round() as u64
    }
}

pub(crate) fn format_num(v: f64) -> String {
    if (v - v.round()).abs() < EPS {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.4}");
        s.trim_end_matches('0').trim_end_matches('.').to_owned()
    }
}

pub(crate) fn parse_f64(raw: Option<&str>, default: f64) -> f64 {
    raw.and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

pub(crate) fn parse_i32(raw: Option<&str>, default: i32) -> i32 {
    raw.and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite())
        .map(|v| v.round() as i32)
        .unwrap_or(default)
}

pub(crate) fn parse_u32(raw: Option<&str>, default: u32) -> u32 {
    raw.and_then(|s| s.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .map(|v| v.round().clamp(0.0, u32::MAX as f64) as u32)
        .unwrap_or(default)
}

pub(crate) fn parse_bool(raw: Option<&str>, default: bool) -> bool {
    let Some(s) = raw.map(|v| v.trim().to_ascii_lowercase()) else {
        return default;
    };
    if s.is_empty() {
        return default;
    }
    match s.as_str() {
        "1" | "true" | "yes" | "on" => true,
        "0" | "false" | "no" | "off" => false,
        _ => parse_i32(Some(&s), i32::from(default)) != 0,
    }
}

/// Parses an `emp_cap_point.teamOwner` value per `empires.fgd`:
/// `0 = Neutral`, `1 = Northern Faction (NF)`, `2 = Brenodi Empire (BE/Imp)`.
pub(crate) fn parse_empires_cap_owner(param: &str) -> i32 {
    let p = param.trim().to_ascii_lowercase();
    match p.as_str() {
        "0" | "neutral" | "none" => 0,
        "1" | "nf" | "northern" | "team1" => 1,
        "2" | "imp" | "be" | "brenodi" | "imperial" | "team2" => 2,
        _ => parse_i32(Some(&p), 0).clamp(0, 2),
    }
}

/// Parses an Empires listener/drain `TeamNum` value (`0=Both`, `2=NF`, `3=BE`).
pub(crate) fn parse_empires_team_num(raw: Option<&str>, default: i32) -> i32 {
    let Some(s) = raw.map(|v| v.trim().to_ascii_lowercase()) else {
        return default;
    };
    match s.as_str() {
        "0" | "both" | "all" => 0,
        "2" | "nf" | "northern" => 2,
        "3" | "be" | "imp" | "brenodi" | "imperial" => 3,
        _ => parse_i32(Some(&s), default),
    }
}

/// Deterministic 64-bit LCG step (identical on Linux and Windows/Wine).
pub(crate) fn lcg_next(state: u64) -> u64 {
    state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407)
}

/// Maps an `emp_logic_research_listener` event kind name to its bit in `listen_mask`.
pub(crate) fn research_kind_bit(kind: &str) -> Option<u8> {
    match kind.trim().to_ascii_lowercase().as_str() {
        "completed" | "complete" => Some(1 << 0),
        "cancelled" | "canceled" | "cancel" => Some(1 << 1),
        "begun" | "begin" | "started" | "start" => Some(1 << 2),
        "paused" | "pause" => Some(1 << 3),
        "resumed" | "resume" => Some(1 << 4),
        "starved" | "starve" => Some(1 << 5),
        "reverted" | "revert" => Some(1 << 6),
        _ => None,
    }
}

/// Parses a `FireResearch` stimulus string formatted as `"team:kind:name"`.
pub(crate) fn parse_research_event_param(param: &str) -> Option<(i32, String, String)> {
    let mut parts = param.splitn(3, ':');
    let team_raw = parts.next()?.trim();
    let kind_raw = parts.next()?.trim();
    let name_raw = parts.next().map(str::trim).unwrap_or("");
    if kind_raw.is_empty() {
        return None;
    }
    let team_num = parse_empires_team_num(Some(team_raw), 0);
    Some((team_num, kind_raw.to_ascii_lowercase(), name_raw.to_owned()))
}
