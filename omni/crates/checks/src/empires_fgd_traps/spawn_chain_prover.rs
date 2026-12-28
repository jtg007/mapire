//! Flag-push `pointNumber` integrity and `2^N` mathematical spawn-chain deadlock prover.

use std::collections::BTreeMap;

use omni_map::{Entity, Map};

use super::{parse_int, push_empires_finding};
use crate::SuggestedFix;
use crate::empires::prop_ci;
use crate::model::{CheckFinding, Severity};

const MAX_PROVER_CAP_POINTS: usize = 12;
const OWNER_NEUTRAL: u8 = 0;
const OWNER_NF: u8 = 2;
const OWNER_BE: u8 = 3;

struct CapNode<'a> {
    ent: &'a Entity,
    point_number: i32,
    initial_owner: u8,
    can_nf_cap: bool,
    can_imp_cap: bool,
}

struct SpawnNode {
    team: u8,
    targetname_lc: String,
    spawn_enabled: bool,
    point_number: i32,
}

/// Whether a team can capture the flag, from the start or once something in the map allows it.
/// The game takes a missing `canNFCap` / `canImpCap` for "no".
fn may_capture(map: &Map, cap: &Entity, key: &str, allow: &str) -> bool {
    if prop_ci(cap, key).is_some_and(|v| !matches!(v.trim(), "" | "0")) {
        return true;
    }
    let name = prop_ci(cap, "targetname").unwrap_or("").trim();
    let name = name.to_ascii_lowercase();
    map.entities
        .iter()
        .flat_map(|e| &e.connections)
        .filter(|c| c.input.trim().eq_ignore_ascii_case(allow))
        .map(|c| c.target.trim().to_ascii_lowercase())
        .any(|target| match target.strip_suffix('*') {
            Some(start) => !name.is_empty() && name.starts_with(start),
            None => !target.is_empty() && (target == name || target == "emp_cap_point"),
        })
}

/// Validates `emp_cap_point` `pointNumber` integrity and proves absence of spawn-chain deadlocks.
pub(crate) fn check_cap_point_integrity_and_deadlocks(map: &Map, findings: &mut Vec<CheckFinding>) {
    let caps: Vec<CapNode<'_>> = map
        .entities
        .iter()
        .filter(|e| e.classname.eq_ignore_ascii_case("emp_cap_point"))
        .map(|ent| CapNode {
            ent,
            point_number: parse_int(ent, "pointNumber").unwrap_or(0),
            initial_owner: parse_cap_initial_owner(ent),
            can_nf_cap: may_capture(map, ent, "canNFCap", "InputNFEnable"),
            can_imp_cap: may_capture(map, ent, "canImpCap", "InputImpEnable"),
        })
        .collect();
    if caps.is_empty() {
        return;
    }

    let mut by_number: BTreeMap<i32, Vec<&str>> = BTreeMap::new();
    let (mut uncapturable, mut without_players) = (Vec::new(), Vec::new());
    let mut without_teams = Vec::new();
    for cap in &caps {
        by_number
            .entry(cap.point_number)
            .or_default()
            .push(&cap.ent.id);
        if !cap.can_nf_cap && !cap.can_imp_cap {
            let said = |key| prop_ci(cap.ent, key).is_some_and(|v| !v.trim().is_empty());
            if said("canNFCap") || said("canImpCap") {
                uncapturable.push(cap.ent.id.clone());
            } else {
                without_teams.push(cap.ent.id.clone());
            }
        }
        let nobody = |key| parse_int(cap.ent, key).unwrap_or(0) < 1;
        if (cap.can_nf_cap && nobody("playersRequiredNF"))
            || (cap.can_imp_cap && nobody("playersRequiredImp"))
        {
            without_players.push(cap.ent.id.clone());
        }
    }

    let (mut dup_ids, mut dup_nums) = (Vec::new(), Vec::new());
    for (num, ids) in by_number.iter().filter(|(_, ids)| ids.len() > 1) {
        dup_nums.push(num.to_string());
        dup_ids.extend(ids.iter().map(|s| (*s).to_owned()));
    }
    if !dup_ids.is_empty() {
        let (n, nums) = (dup_ids.len(), dup_nums.join(", "));
        push_empires_finding(
            findings,
            "cap_point_duplicate_number",
            Severity::Error,
            format!("{n} `emp_cap_point` entities share duplicate `pointNumber` value(s): {nums}."),
            format!("{n} `emp_cap_point`-Entitäten teilen doppelte `pointNumber`-Werte: {nums}."),
            dup_ids,
            None,
        );
    }

    let (mut spawns, mut unknown_spawns) = (Vec::new(), Vec::new());
    for e in &map.entities {
        let team = if e.classname.eq_ignore_ascii_case("emp_info_player_nf") {
            OWNER_NF
        } else if e.classname.eq_ignore_ascii_case("emp_info_player_imp") {
            OWNER_BE
        } else {
            continue;
        };
        let point_number = parse_int(e, "pointNumber").unwrap_or(0);
        if point_number > 0 && !by_number.contains_key(&point_number) {
            unknown_spawns.push(e.id.clone());
        }
        spawns.push(SpawnNode {
            team,
            targetname_lc: prop_ci(e, "targetname")
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase(),
            spawn_enabled: prop_ci(e, "spawnEnabled").map(str::trim).unwrap_or("1") != "0",
            point_number,
        });
    }
    if !unknown_spawns.is_empty() {
        let n = unknown_spawns.len();
        push_empires_finding(
            findings,
            "spawn_unknown_point_number",
            Severity::Warning,
            format!(
                "{n} `emp_info_player_*` spawn(s) reference a `pointNumber > 0` matching no `emp_cap_point`."
            ),
            format!(
                "{n} `emp_info_player_*`-Spawn(s) verweisen auf eine `pointNumber > 0` ohne passenden `emp_cap_point`."
            ),
            unknown_spawns,
            None,
        );
    }
    if !uncapturable.is_empty() {
        let n = uncapturable.len();
        push_empires_finding(
            findings,
            "cap_point_uncapturable",
            Severity::Warning,
            format!(
                "{n} `emp_cap_point` entity/entities have both `canNFCap=0` and `canImpCap=0`."
            ),
            format!(
                "{n} `emp_cap_point`-Entität(en) haben sowohl `canNFCap=0` als auch `canImpCap=0`."
            ),
            uncapturable,
            None,
        );
    }
    if !without_teams.is_empty() {
        let n = without_teams.len();
        push_empires_finding(
            findings,
            "cap_point_without_teams",
            Severity::Error,
            format!(
                "{n} `emp_cap_point` entity/entities say neither `canNFCap` nor `canImpCap`. The game then lets nobody capture the flag."
            ),
            format!(
                "{n} `emp_cap_point`-Entität(en) sagen weder `canNFCap` noch `canImpCap`. Das Spiel lässt die Flagge dann niemanden einnehmen."
            ),
            without_teams.clone(),
            Some(SuggestedFix::SetEntityProperties {
                entity_ids: without_teams,
                properties: ["canNFCap", "canImpCap"]
                    .map(|k| (k.to_owned(), "1".to_owned()))
                    .to_vec(),
            }),
        );
    }
    if !without_players.is_empty() {
        let n = without_players.len();
        // The repair must not overwrite numbers that the author has set.
        let nobody = |key: &str| {
            caps.iter()
                .filter(|c| without_players.contains(&c.ent.id))
                .all(|c| parse_int(c.ent, key).unwrap_or(0) < 1)
        };
        let keys = ["playersRequiredNF", "playersRequiredImp"];
        let fix = keys
            .iter()
            .all(|k| nobody(k))
            .then(|| SuggestedFix::SetEntityProperties {
                entity_ids: without_players.clone(),
                properties: keys.map(|k| (k.to_owned(), "1".to_owned())).to_vec(),
            });
        push_empires_finding(
            findings,
            "cap_point_without_players",
            Severity::Error,
            format!(
                "{n} `emp_cap_point` entity/entities miss `playersRequiredNF` or `playersRequiredImp` (at least 1). The game then counts a team as present all the time: the flag stays contested and fires `OnNeutral` twice a second."
            ),
            format!(
                "{n} `emp_cap_point`-Entität(en) fehlt `playersRequiredNF` oder `playersRequiredImp` (mindestens 1). Das Spiel hält dann immer ein Team für anwesend: Die Flagge bleibt umkämpft und feuert zweimal je Sekunde `OnNeutral`."
            ),
            without_players,
            fix,
        );
    }
    if caps.len() <= MAX_PROVER_CAP_POINTS && !spawns.is_empty() {
        prove_spawn_chain_deadlocks(map, &caps, &spawns, findings);
    }
}

fn prove_spawn_chain_deadlocks(
    map: &Map,
    caps: &[CapNode<'_>],
    spawns: &[SpawnNode],
    findings: &mut Vec<CheckFinding>,
) {
    let n = caps.len();
    let has_nf_rax = has_built_entity(map, "emp_building_nf_barracks");
    let has_be_rax = has_built_entity(map, "emp_building_imp_barracks");
    let init_owners: Vec<u8> = caps.iter().map(|c| c.initial_owner).collect();
    for (team, name, has_rax) in [(OWNER_NF, "NF", has_nf_rax), (OWNER_BE, "BE", has_be_rax)] {
        if has_rax {
            continue;
        }
        let flags = init_owners.iter().filter(|&&o| o == team).count();
        let has_spawns = spawns.iter().any(|s| s.team == team);
        if count_active_spawns(caps, spawns, &init_owners, team, false) == 0
            && (flags >= 1 || has_spawns)
        {
            emit_deadlock(findings, caps, name, "initial");
            return;
        }
    }

    let mut owners = vec![OWNER_NEUTRAL; n];
    for mask in 0..(1usize << n) {
        let Some(()) = fill_reachable_owners(caps, mask, &mut owners) else {
            continue;
        };
        for (team, name, has_rax) in [(OWNER_NF, "NF", has_nf_rax), (OWNER_BE, "BE", has_be_rax)] {
            if has_rax {
                continue;
            }
            let flags = owners.iter().filter(|&&o| o == team).count();
            if flags > 0 && flags < n && count_active_spawns(caps, spawns, &owners, team, true) == 0
            {
                let desc = caps
                    .iter()
                    .enumerate()
                    .map(|(i, c)| format!("P{}={}", c.point_number, owner_label(owners[i])))
                    .collect::<Vec<_>>()
                    .join(", ");
                emit_deadlock(findings, caps, name, &desc);
                return;
            }
        }
    }
}

fn fill_reachable_owners(caps: &[CapNode<'_>], mask: usize, owners: &mut [u8]) -> Option<()> {
    for (i, cap) in caps.iter().enumerate() {
        let want_be = ((mask >> i) & 1) != 0;
        owners[i] = match (cap.can_nf_cap, cap.can_imp_cap) {
            (false, false) if !want_be => cap.initial_owner,
            (true, false) if cap.initial_owner == OWNER_NF && !want_be => OWNER_NF,
            (true, false) if cap.initial_owner != OWNER_NF => {
                if want_be {
                    cap.initial_owner
                } else {
                    OWNER_NF
                }
            }
            (false, true) if cap.initial_owner == OWNER_BE && !want_be => OWNER_BE,
            (false, true) if cap.initial_owner != OWNER_BE => {
                if want_be {
                    OWNER_BE
                } else {
                    cap.initial_owner
                }
            }
            (true, true) => {
                if want_be {
                    OWNER_BE
                } else {
                    OWNER_NF
                }
            }
            _ => return None,
        };
    }
    Some(())
}

fn count_active_spawns(
    caps: &[CapNode<'_>],
    spawns: &[SpawnNode],
    owners: &[u8],
    team: u8,
    apply_cap_io: bool,
) -> usize {
    spawns
        .iter()
        .filter(|s| s.team == team)
        .filter(|s| {
            let (mut io_enable, mut io_disable) = (false, false);
            if apply_cap_io && !s.targetname_lc.is_empty() {
                for (i, cap) in caps.iter().enumerate() {
                    let (out_name, can_fire) = match owners[i] {
                        OWNER_NF => ("OnNFCap", cap.can_nf_cap),
                        OWNER_BE => ("OnImpCap", cap.can_imp_cap),
                        _ => continue,
                    };
                    if !can_fire {
                        continue;
                    }
                    for conn in &cap.ent.connections {
                        if !conn.output.eq_ignore_ascii_case(out_name)
                            || !target_matches_wildcard(&conn.target, &s.targetname_lc)
                        {
                            continue;
                        }
                        let inp = conn.input.trim();
                        if inp.eq_ignore_ascii_case("InputDisable") {
                            io_disable = true;
                        } else if inp.eq_ignore_ascii_case("InputEnable")
                            || (team == OWNER_NF && inp.eq_ignore_ascii_case("InputNFEnable"))
                            || (team == OWNER_BE && inp.eq_ignore_ascii_case("InputImpEnable"))
                        {
                            io_enable = true;
                        }
                    }
                }
            }
            let enabled = if io_disable {
                false
            } else if io_enable {
                true
            } else {
                s.spawn_enabled
            };
            enabled
                && (s.point_number == 0
                    || caps
                        .iter()
                        .enumerate()
                        .any(|(i, c)| c.point_number == s.point_number && owners[i] == team))
        })
        .count()
}

fn emit_deadlock(findings: &mut Vec<CheckFinding>, caps: &[CapNode<'_>], team: &str, mask: &str) {
    push_empires_finding(
        findings,
        "spawn_chain_deadlock",
        Severity::Error,
        format!(
            "Spawn-chain deadlock proven for team {team} in state [{mask}]: 0 active spawns remain."
        ),
        format!(
            "Spawn-Ketten-Deadlock für Team {team} im Zustand [{mask}] bewiesen: 0 aktive Spawns übrig."
        ),
        caps.iter().map(|c| c.ent.id.clone()).collect(),
        None,
    );
}

fn parse_cap_initial_owner(ent: &Entity) -> u8 {
    if let Some(v) = parse_int(ent, "initialOwner") {
        return match v {
            2 => OWNER_NF,
            3 => OWNER_BE,
            _ => OWNER_NEUTRAL,
        };
    }
    match parse_int(ent, "teamOwner").unwrap_or(0) {
        1 => OWNER_NF,
        2 => OWNER_BE,
        _ => OWNER_NEUTRAL,
    }
}

fn owner_label(owner: u8) -> &'static str {
    match owner {
        OWNER_NF => "NF",
        OWNER_BE => "BE",
        _ => "N",
    }
}

fn target_matches_wildcard(pattern: &str, name_lc: &str) -> bool {
    let pat = pattern.trim().to_ascii_lowercase();
    if let Some(prefix) = pat.strip_suffix('*') {
        name_lc.starts_with(prefix)
    } else {
        name_lc == pat
    }
}

fn has_built_entity(map: &Map, classname: &str) -> bool {
    map.entities.iter().any(|e| {
        e.classname.eq_ignore_ascii_case(classname)
            && prop_ci(e, "startBuilt").map(str::trim).unwrap_or("1") != "0"
    })
}
