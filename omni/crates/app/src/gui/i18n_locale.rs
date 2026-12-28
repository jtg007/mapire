//! Language enum, cross-platform system locale detection (`DE`/`EN`), and concise FGD label mapping.

/// Supported UI languages (per `BAUPLAN.md` section 13: UI in DE + EN, code & commands in EN).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Lang {
    De,
    #[default]
    En,
}

impl Lang {
    pub fn toggle(self) -> Self {
        match self {
            Self::De => Self::En,
            Self::En => Self::De,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::De => "DE",
            Self::En => "EN",
        }
    }

    /// Reads a stored or typed language code (`de` / `en`, any case).
    pub fn parse(code: &str) -> Option<Self> {
        [Self::De, Self::En]
            .into_iter()
            .find(|l| l.code().eq_ignore_ascii_case(code.trim()))
    }

    /// Detects the preferred UI language (`DE` or `EN`) from the operating system locale.
    ///
    /// - Checks POSIX locale environment variables (`LC_ALL`, `LC_MESSAGES`, `LANGUAGE`, `LANG`)
    ///   in standard priority order.
    /// - On Windows, falls back to `GetUserDefaultUILanguage()` when POSIX env vars are unset.
    /// - Defaults to [`Lang::En`] for all non-German or neutral (`C`/`POSIX`) locales.
    pub fn detect_system() -> Self {
        let env_val = |k: &str| std::env::var(k).ok();
        if let Some(detected) = Self::detect_from_env(
            env_val("LC_ALL").as_deref(),
            env_val("LC_MESSAGES").as_deref(),
            env_val("LANGUAGE").as_deref(),
            env_val("LANG").as_deref(),
        ) {
            return detected;
        }
        #[cfg(windows)]
        {
            Self::from_windows_lang_id(windows_user_ui_lang_id())
        }
        #[cfg(not(windows))]
        Self::En
    }

    /// Resolves a UI language from standard POSIX / GNU gettext locale environment values:
    /// `LC_ALL` -> effective neutral (`C`/`POSIX`) guard -> `LANGUAGE` chain -> `LC_MESSAGES` -> `LANG`.
    pub fn detect_from_env(
        lc_all: Option<&str>,
        lc_messages: Option<&str>,
        language: Option<&str>,
        lang: Option<&str>,
    ) -> Option<Self> {
        fn non_empty(v: Option<&str>) -> Option<&str> {
            v.map(str::trim).filter(|s| !s.is_empty())
        }

        // 1. `LC_ALL` overrides every other variable in POSIX & GNU gettext.
        if let Some(raw) = non_empty(lc_all) {
            if is_posix_neutral_locale(raw) {
                return Some(Self::En);
            }
            if let Some(parsed) = Self::from_locale_tag(raw) {
                return Some(parsed);
            }
        }

        // 2. If the effective locale (`LC_MESSAGES` or `LANG`) is `C`/`POSIX`, GNU gettext
        //    ignores `LANGUAGE` and stays neutral English.
        let effective = non_empty(lc_messages).or_else(|| non_empty(lang));
        if let Some(eff) = effective
            && is_posix_neutral_locale(eff)
        {
            return Some(Self::En);
        }

        // 3. GNU `LANGUAGE` colon-separated preference chain overrides non-neutral `LC_MESSAGES`/`LANG`.
        if let Some(raw) = non_empty(language)
            && let Some(parsed) = Self::from_locale_tag(raw)
        {
            return Some(parsed);
        }

        // 4. Fall back to `LC_MESSAGES`, then `LANG`.
        for raw in [lc_messages, lang].into_iter().filter_map(non_empty) {
            if let Some(parsed) = Self::from_locale_tag(raw) {
                return Some(parsed);
            }
        }
        None
    }

    /// Parses a POSIX (`de_DE.UTF-8`, `de_AT@euro`, `en_US`), BCP-47 (`de-DE`, `de-CH`), or
    /// colon-separated GNU `LANGUAGE` (`fr_FR:de_DE:en_US`) locale tag into `Lang`.
    ///
    /// - `"de"` returns `Some(Lang::De)` immediately.
    /// - `"en"`, `"C"`, or `"POSIX"` terminates the chain with `Some(Lang::En)`.
    /// - Unsupported languages (e.g. `"fr_FR"`) allow later entries in the fallback chain to match,
    ///   defaulting to `Some(Lang::En)` if no supported language appears.
    pub fn from_locale_tag(raw: &str) -> Option<Self> {
        let mut saw_any = false;
        for part in raw.split(':') {
            let trimmed = part.trim();
            if trimmed.is_empty() {
                continue;
            }
            let base = trimmed.split(['.', '@']).next().unwrap_or("").trim();
            if base.is_empty() {
                continue;
            }
            if base.eq_ignore_ascii_case("C") || base.eq_ignore_ascii_case("POSIX") {
                return Some(Self::En);
            }
            saw_any = true;
            let primary = base.split(['_', '-']).next().unwrap_or("");
            if primary.eq_ignore_ascii_case("de") {
                return Some(Self::De);
            }
            if primary.eq_ignore_ascii_case("en") {
                return Some(Self::En);
            }
        }
        saw_any.then_some(Self::En)
    }

    /// Maps a Windows Win32 `LANGID` (`GetUserDefaultUILanguage`) to `Lang::De` or `Lang::En`.
    /// Primary language ID `0x07` (`LANG_GERMAN`) covers `de-DE`, `de-CH`, `de-AT`, `de-LU`, `de-LI`.
    pub const fn from_windows_lang_id(lang_id: u16) -> Self {
        const LANG_GERMAN: u16 = 0x07;
        if (lang_id & 0x03FF) == LANG_GERMAN {
            Self::De
        } else {
            Self::En
        }
    }
}

fn is_posix_neutral_locale(raw: &str) -> bool {
    let base = raw.split(['.', '@']).next().unwrap_or("").trim();
    base.eq_ignore_ascii_case("C") || base.eq_ignore_ascii_case("POSIX")
}

#[cfg(windows)]
fn windows_user_ui_lang_id() -> u16 {
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetUserDefaultUILanguage() -> u16;
    }
    // SAFETY: `GetUserDefaultUILanguage` takes no pointers and returns a plain `LANGID` (`u16`).
    unsafe { GetUserDefaultUILanguage() }
}

/// Translates runtime MCP agent status labels (`"Paused"`, `"Running <tool>"`) for the UI.
pub fn localized_agent_status(raw: &str, lang: Lang) -> String {
    if lang != Lang::De {
        return raw.to_owned();
    }
    if raw.eq_ignore_ascii_case("Paused") {
        "Pausiert".to_owned()
    } else if raw.eq_ignore_ascii_case("Idle") {
        "Bereit".to_owned()
    } else if let Some(rest) = raw.strip_prefix("Running ") {
        format!("Läuft: {rest}")
    } else {
        raw.to_owned()
    }
}

/// Maps verbose Source/Empires FGD display names to concise, zero-truncation studio labels.
pub fn concise_fgd_label(prop_key: &str, raw_display: &str, lang: Lang) -> String {
    // Disambiguate exact-case Empires `"Skin"` (map camo theme on `emp_info_params`) vs lowercase
    // `"skin"` (3D model texture index on props) before case-insensitive lookup.
    if prop_key == "Skin" {
        return match lang {
            Lang::En => "Map Theme".to_owned(),
            Lang::De => "Karten-Stil".to_owned(),
        };
    }
    let key_low = prop_key.to_ascii_lowercase();
    let curated = match (key_low.as_str(), lang) {
        ("movedir", Lang::En) => Some("Move Direction"),
        ("movedir", Lang::De) => Some("Bewegungsrichtung"),
        ("wait", Lang::En) => Some("Reset Delay"),
        ("wait", Lang::De) => Some("Rückstellzeit"),
        ("speed", Lang::En) => Some("Speed"),
        ("speed", Lang::De) => Some("Tempo"),
        ("lip", Lang::En) => Some("Lip"),
        ("lip", Lang::De) => Some("Überstand (Lip)"),
        ("targetname", Lang::En) | ("targetname", Lang::De) => Some("Name"),
        ("angles", Lang::En) => Some("Angles (P Y R)"),
        ("angles", Lang::De) => Some("Winkel (P Y R)"),
        ("origin", Lang::En) => Some("Origin"),
        ("origin", Lang::De) => Some("Ursprung"),
        ("_light", Lang::En) => Some("Light (RGBI)"),
        ("_light", Lang::De) => Some("Licht (RGBI)"),
        ("_ambient", Lang::En) => Some("Ambient"),
        ("_ambient", Lang::De) => Some("Umgebungslicht"),
        ("_quadratic_attn", Lang::En) => Some("Attenuation"),
        ("_quadratic_attn", Lang::De) => Some("Dämpfung"),
        ("_linear_attn", Lang::En) => Some("Linear Falloff"),
        ("_linear_attn", Lang::De) => Some("Weicher Abfall"),
        ("pitch", Lang::En) => Some("Sun Pitch"),
        ("pitch", Lang::De) => Some("Sonnenneigung"),
        ("fogcolor", Lang::En) => Some("Fog Color"),
        ("fogcolor", Lang::De) => Some("Nebelfarbe"),
        ("fogcolor2", Lang::En) => Some("Fog Blend"),
        ("fogcolor2", Lang::De) => Some("Nebelfarbe 2"),
        ("fogstart", Lang::En) => Some("Fog Start"),
        ("fogstart", Lang::De) => Some("Nebel-Start"),
        ("fogend", Lang::En) => Some("Fog End"),
        ("fogend", Lang::De) => Some("Nebel-Ende"),
        ("fogenable", Lang::En) => Some("Fog Enabled"),
        ("fogenable", Lang::De) => Some("Nebel aktiv"),
        ("farz", Lang::En) => Some("Far Clip (farz)"),
        ("farz", Lang::De) => Some("Sichtweite (farz)"),
        ("startdisabled" | "start_disabled", Lang::En) => Some("Start Disabled"),
        ("startdisabled" | "start_disabled", Lang::De) => Some("Deaktiviert"),
        ("parentname", Lang::En) => Some("Parent"),
        ("parentname", Lang::De) => Some("Elternobjekt"),
        ("target", Lang::En) => Some("Target"),
        ("target", Lang::De) => Some("Zielobjekt"),
        ("filtername", Lang::En) => Some("Filter"),
        ("filtername", Lang::De) => Some("Filter-Objekt"),
        ("model", Lang::En) => Some("Model"),
        ("model", Lang::De) => Some("Modell"),
        ("skin", Lang::En) => Some("Model Skin"),
        ("skin", Lang::De) => Some("Variante (Skin)"),
        ("solid", Lang::En) => Some("Collision"),
        ("solid", Lang::De) => Some("Kollision"),
        ("solidity", Lang::En) => Some("Solidity"),
        ("solidity", Lang::De) => Some("Festigkeit"),
        ("solidbsp", Lang::En) => Some("Walkable Platform"),
        ("solidbsp", Lang::De) => Some("Begehbare Plattform"),
        ("vrad_brush_cast_shadows", Lang::En) => Some("Cast Shadows"),
        ("vrad_brush_cast_shadows", Lang::De) => Some("Schatten werfen"),
        ("startopen", Lang::En) => Some("Starts Open"),
        ("startopen", Lang::De) => Some("Startet offen"),
        ("portalversion", Lang::En) => Some("Portal Version"),
        ("portalversion", Lang::De) => Some("Portal-Version"),
        ("disableshadows", Lang::En) => Some("No Shadows"),
        ("disableshadows", Lang::De) => Some("Keine Schatten"),
        ("rendercolor", Lang::En) => Some("Tint (RGB)"),
        ("rendercolor", Lang::De) => Some("Farbton (RGB)"),
        ("renderamt", Lang::En) => Some("Opacity"),
        ("renderamt", Lang::De) => Some("Deckkraft"),
        ("impreinf", Lang::En) => Some("BE Tickets"),
        ("impreinf", Lang::De) => Some("BE-Tickets"),
        ("nfreinf", Lang::En) => Some("NF Tickets"),
        ("nfreinf", Lang::De) => Some("NF-Tickets"),
        ("impres", Lang::En) => Some("BE Resources"),
        ("impres", Lang::De) => Some("BE-Ressourcen"),
        ("nfres", Lang::En) => Some("NF Resources"),
        ("nfres", Lang::De) => Some("NF-Ressourcen"),
        ("allowedteams", Lang::En) => Some("Allowed Teams"),
        ("allowedteams", Lang::De) => Some("Teams"),
        ("autoresearch", Lang::En) => Some("Auto Research"),
        ("autoresearch", Lang::De) => Some("Auto-Forschung"),
        ("spawnenabled", Lang::En) => Some("Spawn Enabled"),
        ("spawnenabled", Lang::De) => Some("Spawn aktiv"),
        ("pointnumber", Lang::En) => Some("Flag Number"),
        ("pointnumber", Lang::De) => Some("Flaggen-Nr."),
        ("startbuilt", Lang::En) => Some("Start Built"),
        ("startbuilt", Lang::De) => Some("Vorgebaut"),
        ("recyclegivesrefund", Lang::En) => Some("Recycle Refund"),
        ("recyclegivesrefund", Lang::De) => Some("Abriss-Erstattung"),
        ("resourcessecond", Lang::En) => Some("Res / Sec"),
        ("resourcessecond", Lang::De) => Some("Ress. / Sek."),
        ("fademindist", Lang::En) => Some("Fade Start"),
        ("fademindist", Lang::De) => Some("Ausbl. Start"),
        ("fademaxdist", Lang::En) => Some("Fade End"),
        ("fademaxdist", Lang::De) => Some("Ausbl. Ende"),
        ("stfu" | "solidonspawn", Lang::En) => Some("Built at Start"),
        ("stfu" | "solidonspawn", Lang::De) => Some("Sofort gebaut"),
        ("initialowner", Lang::En) => Some("Start Team"),
        ("teamowner", Lang::En) => Some("Owned By"),
        ("initialowner" | "teamowner", Lang::De) => Some("Start-Team"),
        ("locationname", Lang::En) => Some("Flag Label"),
        ("locationname", Lang::De) => Some("Flaggen-Name"),
        ("timetocap", Lang::En) => Some("Capture Time (s)"),
        ("timetocap", Lang::De) => Some("Einnahme-Zeit (s)"),
        ("linearmap", Lang::En) => Some("Sequential Push"),
        ("linearmap", Lang::De) => Some("Reihenfolge (Push)"),
        ("maximumhealth", Lang::En) => Some("Max Health"),
        ("maximumhealth", Lang::De) => Some("Max. Leben"),
        ("timetorespawn", Lang::En) => Some("Respawn Time (s)"),
        ("timetorespawn", Lang::De) => Some("Wiederaufbau (s)"),
        ("damage", Lang::En) => Some("Damage"),
        ("damage", Lang::De) => Some("Schaden"),
        ("damagetype", Lang::En) => Some("Damage Type"),
        ("damagetype", Lang::De) => Some("Schadensart"),
        ("damagemodel", Lang::En) => Some("Damage Curve"),
        ("damagemodel", Lang::De) => Some("Schadensverlauf"),
        ("message", Lang::En) => Some("Map Title"),
        ("message", Lang::De) => Some("Karten-Titel"),
        ("skyname", Lang::En) => Some("Sky Backdrop"),
        ("skyname", Lang::De) => Some("Himmel (Skybox)"),
        ("detailvbsp", Lang::En) => Some("Grass Rules File"),
        ("detailvbsp", Lang::De) => Some("Gras-Datei (.vbsp)"),
        ("detailmaterial", Lang::En) => Some("Grass Sprite Sheet"),
        ("detailmaterial", Lang::De) => Some("Gras-Texturbogen"),
        ("maxpropscreenwidth", Lang::En) => Some("Fade Start (px)"),
        ("maxpropscreenwidth", Lang::De) => Some("Ausblenden ab (px)"),
        ("minpropscreenwidth", Lang::En) => Some("Fade End (px)"),
        ("minpropscreenwidth", Lang::De) => Some("Ausgeblendet (px)"),
        ("coldworld", Lang::En) => Some("Cold Breath (HL2)"),
        ("coldworld", Lang::De) => Some("Atem-Dampf (HL2)"),
        ("startdark", Lang::En) => Some("Fade In from Black"),
        ("startdark", Lang::De) => Some("Schwarz-Einblende"),
        ("gametitle", Lang::En) => Some("Show HL2 Title"),
        ("gametitle", Lang::De) => Some("HL2-Titel zeigen"),
        ("chaptertitle", Lang::En) => Some("Chapter Text"),
        ("chaptertitle", Lang::De) => Some("Kapitel-Text"),
        ("effect_name", Lang::En) => Some("Particle Effect"),
        ("effect_name", Lang::De) => Some("Partikel-Effekt"),
        ("start_active", Lang::En) => Some("Start Active"),
        ("start_active", Lang::De) => Some("Sofort aktiv"),
        _ => None,
    };
    if let Some(s) = curated {
        return s.to_owned();
    }
    let base = if raw_display.trim().is_empty() {
        prop_key
    } else {
        raw_display.trim()
    };
    if base.len() > 17
        && let Some((head, _)) = base.split_once(" (")
        && !head.trim().is_empty()
    {
        return head.trim().to_owned();
    }
    base.to_owned()
}
