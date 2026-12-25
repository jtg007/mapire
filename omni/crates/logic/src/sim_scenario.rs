use serde::{Deserialize, Serialize};

/// Authentic Empires server population presets for deterministic scenario testing.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum PopulationPreset {
    /// 14-player seeder server (`7 NF / 7 BE`).
    Seeder14,
    /// 32-player mid-size server (`16 NF / 16 BE`).
    Mid32,
    /// 64-player full-war server (`32 NF / 32 BE`).
    Full64,
}

impl PopulationPreset {
    /// Total player count represented by this preset.
    pub const fn players_total(self) -> u32 {
        match self {
            Self::Seeder14 => 14,
            Self::Mid32 => 32,
            Self::Full64 => 64,
        }
    }

    /// Northern Faction player count represented by this preset.
    pub const fn nf_players(self) -> u32 {
        self.players_total() / 2
    }

    /// Brenodi Empire player count represented by this preset.
    pub const fn be_players(self) -> u32 {
        self.players_total() - self.nf_players()
    }

    /// Builds an `EmpiresSimScenario` using this preset's population counts and defaults.
    pub fn to_scenario(self) -> EmpiresSimScenario {
        EmpiresSimScenario::for_population(self.players_total())
    }
}

/// Scripted research lifecycle event scheduled during `simulate_empires_scenario`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResearchSimEvent {
    pub time_s: f64,
    /// Empires team number (`2 = NF`, `3 = BE`).
    pub team_num: i32,
    /// One of `completed`, `cancelled`, `begun`, `paused`, `resumed`, `starved`, `reverted`.
    pub event_kind: String,
    pub research_name: String,
}

impl ResearchSimEvent {
    /// Creates a scripted research event.
    pub fn new(
        time_s: f64,
        team_num: i32,
        event_kind: impl Into<String>,
        research_name: impl Into<String>,
    ) -> Self {
        Self {
            time_s,
            team_num,
            event_kind: event_kind.into(),
            research_name: research_name.into(),
        }
    }
}

/// Deterministic Empires match state parameters for `IoSimulator`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EmpiresSimScenario {
    /// Total server population (e.g. 14, 32, 64 — split evenly NF/BE unless overridden).
    pub players_total: u32,
    pub nf_players: Option<u32>,
    pub be_players: Option<u32>,
    pub alive_ratio: f64,
    pub nf_resources: f64,
    pub be_resources: f64,
    pub nf_tickets: i32,
    pub be_tickets: i32,
    /// Optional scripted research events (`time_s`, `team_num`, `event_kind`, `research_name`).
    #[serde(default)]
    pub research_events: Vec<ResearchSimEvent>,
}

impl Default for EmpiresSimScenario {
    fn default() -> Self {
        Self::for_population(32)
    }
}

impl EmpiresSimScenario {
    /// Creates a scenario split evenly across NF (`2`) and BE (`3`) for `players`
    /// (`14 -> 7/7`, `32 -> 16/16`, `64 -> 32/32`).
    pub fn for_population(players: u32) -> Self {
        let nf = players / 2;
        let be = players.saturating_sub(nf);
        Self {
            players_total: players,
            nf_players: Some(nf),
            be_players: Some(be),
            alive_ratio: 1.0,
            nf_resources: 500.0,
            be_resources: 500.0,
            nf_tickets: 250,
            be_tickets: 250,
            research_events: Vec::new(),
        }
    }

    /// Creates a scenario from a named `PopulationPreset`.
    pub fn from_preset(preset: PopulationPreset) -> Self {
        preset.to_scenario()
    }

    /// Resolves `(nf_players, be_players)` honoring explicit overrides.
    pub fn resolved_team_players(&self) -> (u32, u32) {
        match (self.nf_players, self.be_players) {
            (Some(nf), Some(be)) => (nf, be),
            (Some(nf), None) => (nf, self.players_total.saturating_sub(nf)),
            (None, Some(be)) => (self.players_total.saturating_sub(be), be),
            (None, None) => {
                let half = self.players_total / 2;
                (half, self.players_total.saturating_sub(half))
            }
        }
    }
}

/// Mutable Empires simulation state updated by stimuli and resource drains.
#[derive(Debug, Clone)]
pub(crate) struct EmpiresRuntime {
    pub nf_players: u32,
    pub be_players: u32,
    pub alive_ratio: f64,
    pub nf_resources: f64,
    pub be_resources: f64,
    pub nf_tickets: i32,
    pub be_tickets: i32,
}

impl EmpiresRuntime {
    pub(crate) fn from_scenario(sc: &EmpiresSimScenario) -> Self {
        let (nf_players, be_players) = sc.resolved_team_players();
        Self {
            nf_players,
            be_players,
            alive_ratio: if sc.alive_ratio.is_finite() {
                sc.alive_ratio.clamp(0.0, 1.0)
            } else {
                1.0
            },
            nf_resources: if sc.nf_resources.is_finite() {
                sc.nf_resources.max(0.0)
            } else {
                0.0
            },
            be_resources: if sc.be_resources.is_finite() {
                sc.be_resources.max(0.0)
            } else {
                0.0
            },
            nf_tickets: sc.nf_tickets,
            be_tickets: sc.be_tickets,
        }
    }

    pub(crate) fn players(&self, team_num: i32, alive_only: bool) -> i32 {
        let base = match team_num {
            2 => self.nf_players,
            3 => self.be_players,
            _ => self.nf_players.saturating_add(self.be_players),
        };
        if alive_only {
            ((base as f64) * self.alive_ratio).round() as i32
        } else {
            base as i32
        }
    }

    pub(crate) fn set_players(&mut self, team_num: i32, count: u32) {
        match team_num {
            2 => self.nf_players = count,
            3 => self.be_players = count,
            _ => {
                let half = count / 2;
                self.nf_players = half;
                self.be_players = count.saturating_sub(half);
            }
        }
    }

    pub(crate) fn resources(&self, team_num: i32) -> f64 {
        match team_num {
            2 => self.nf_resources,
            3 => self.be_resources,
            _ => self.nf_resources + self.be_resources,
        }
    }

    pub(crate) fn resources_mut(&mut self, team_num: i32) -> Option<&mut f64> {
        match team_num {
            2 => Some(&mut self.nf_resources),
            3 => Some(&mut self.be_resources),
            _ => None,
        }
    }

    pub(crate) fn set_resources(&mut self, team_num: i32, amount: f64) {
        let clamped = if amount.is_finite() {
            amount.max(0.0)
        } else {
            0.0
        };
        match team_num {
            2 => self.nf_resources = clamped,
            3 => self.be_resources = clamped,
            _ => {
                let half = clamped * 0.5;
                self.nf_resources = half;
                self.be_resources = clamped - half;
            }
        }
    }

    pub(crate) fn tickets(&self, team_num: i32) -> i32 {
        match team_num {
            2 => self.nf_tickets,
            3 => self.be_tickets,
            _ => self.nf_tickets.saturating_add(self.be_tickets),
        }
    }

    pub(crate) fn set_tickets(&mut self, team_num: i32, tickets: i32) {
        match team_num {
            2 => self.nf_tickets = tickets,
            3 => self.be_tickets = tickets,
            _ => {
                let half = tickets / 2;
                self.nf_tickets = half;
                self.be_tickets = tickets.saturating_sub(half);
            }
        }
    }
}
