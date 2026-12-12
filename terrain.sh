#!/bin/bash
#
# terrain.sh - Mapire launcher
# Launches the Mapire V2 desktop application and maintenance/QA workflows.
#

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# ═══════════════════════════════════════════════════════════════════════════
# CONFIGURATION
# ═══════════════════════════════════════════════════════════════════════════

if [ -x "$SCRIPT_DIR/.venv/bin/python" ]; then
    VENV_DIR="$SCRIPT_DIR/.venv"
else
    VENV_DIR="$SCRIPT_DIR/venv"
fi
VENV_PYTHON="$VENV_DIR/bin/python"
V2_REQUIREMENTS_FILE="$SCRIPT_DIR/config/requirements.txt"
V2_NATIVE_MANIFEST="$SCRIPT_DIR/native/mapire_native/Cargo.toml"
RELEASE_METADATA_FILE="$SCRIPT_DIR/config/release.json"
RELEASE_MANIFEST_FILE="$SCRIPT_DIR/release/manifest.json"
V2_PROBE_MODULE="tools.v2_environment"

# ═══════════════════════════════════════════════════════════════════════════
# TERMINAL STYLING
# ═══════════════════════════════════════════════════════════════════════════

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
WHITE='\033[1;37m'
GRAY='\033[0;90m'
NC='\033[0m'
BOLD='\033[1m'
DIM='\033[2m'
INVERT='\033[7m'

if [ ! -t 1 ] || [ -n "${NO_COLOR:-}" ]; then
    RED=''
    GREEN=''
    YELLOW=''
    BLUE=''
    CYAN=''
    MAGENTA=''
    WHITE=''
    GRAY=''
    NC=''
    BOLD=''
    DIM=''
    INVERT=''
fi

BOX_TL='┌'
BOX_TR='┐'
BOX_BL='└'
BOX_BR='┘'
BOX_H='─'
BOX_V='│'

# ═══════════════════════════════════════════════════════════════════════════
# GLOBAL STATE
# ═══════════════════════════════════════════════════════════════════════════

V2_HEALTHY=0
V2_PROJECT_ENV_STATE="missing"
V2_SELECTED_PYTHON="$VENV_PYTHON"
V2_PYTHON_VERSION="unavailable"
V2_PYTHON_COMPATIBLE="unknown"
V2_MINIMUM_PYTHON="3.11"
V2_PROBE_ERROR=""
V2_MISSING_MODULES=()
V2_BROKEN_MODULES=()
V2_NATIVE_STATUS="unknown"
V2_NATIVE_BACKEND="python"
V2_NATIVE_VERSION=""
V2_NATIVE_ABI=""
V2_NATIVE_CAPS=""
V2_NATIVE_DETAIL=""

# ═══════════════════════════════════════════════════════════════════════════
# UTILITY FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

release_metadata_value() {
    local key="$1"
    sed -n "s/^[[:space:]]*\"${key}\"[[:space:]]*:[[:space:]]*\"\([^\"]*\)\"[[:space:]]*,\{0,1\}[[:space:]]*$/\1/p" "$RELEASE_METADATA_FILE" | head -n 1
}

release_source_commit() {
    local commit
    if commit=$(git -C "$SCRIPT_DIR" rev-parse --short HEAD 2>/dev/null) && [ -n "$commit" ]; then
        printf '%s\n' "$commit"
        return 0
    fi
    if [ -f "$RELEASE_MANIFEST_FILE" ]; then
        local manifest_commit
        manifest_commit=$(sed -n 's/^[[:space:]]*"source_commit"[[:space:]]*:[[:space:]]*"\([^"]*\)"[[:space:]]*,\{0,1\}[[:space:]]*$/\1/p' "$RELEASE_MANIFEST_FILE" | head -n 1)
        if [ -n "$manifest_commit" ]; then
            printf '%s\n' "$manifest_commit"
            return 0
        fi
    fi
    printf '%s\n' "unknown"
}

show_version() {
    printf '%s\n' "$(release_metadata_value product_name)"
    printf 'Release: %s\n' "$(release_metadata_value release_identifier)"
    printf 'Status: %s\n' "$(release_metadata_value release_status)"
    printf 'Source commit: %s\n' "$(release_source_commit)"
}

print_box() {
    local title="$1"
    local width=52
    local padding=$(( (width - ${#title}) / 2 ))
    
    echo -e "${CYAN}${BOX_TL}$(printf '%*s' $width '' | tr ' ' "$BOX_H")${BOX_TR}${NC}"
    echo -e "${CYAN}${BOX_V}${NC}${BOLD}${CYAN}$(printf '%*s' $padding '')${title}$(printf '%*s' $((width - padding - ${#title})) '')${NC}${CYAN}${BOX_V}${NC}"
    echo -e "${CYAN}${BOX_BL}$(printf '%*s' $width '' | tr ' ' "$BOX_H")${BOX_BR}${NC}"
}

print_msg() {
    echo -e "${WHITE}$1${NC}"
}

print_error() {
    echo -e "${RED}${BOLD}✗${NC} ${RED}$1${NC}"
}

print_success() {
    echo -e "${GREEN}${BOLD}✓${NC} ${GREEN}$1${NC}"
}

print_warning() {
    echo -e "${YELLOW}${BOLD}⚠${NC} ${YELLOW}$1${NC}"
}

print_info() {
    echo -e "${BLUE}ℹ${NC} ${BLUE}$1${NC}"
}

print_header() {
    echo ""
    print_box "TERRAIN GENERATOR"
    echo ""
    echo -e "${DIM}Empires Mod displacement terrain VMF generator${NC}"
    echo ""
}

wait_enter() {
    if [ -t 0 ]; then
        echo ""
        echo -ne "${DIM}Press ${CYAN}Enter${DIM} to continue...${NC}"
        read -r
    fi
}

# ═══════════════════════════════════════════════════════════════════════════
# V2 ENVIRONMENT MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════

declare -A V2_IMPORT_STATUS=()
declare -A V2_IMPORT_PACKAGE=()
declare -A V2_IMPORT_DETAIL=()
declare -A V2_IMPORT_VERSION=()

python_major_minor() {
    local candidate="$1"
    local version_out
    version_out=$("$candidate" --version 2>&1) || return 1
    if [[ "$version_out" =~ Python[[:space:]]+([0-9]+)\.([0-9]+) ]]; then
        printf '%s.%s\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
        return 0
    fi
    return 1
}

python_meets_minimum() {
    local candidate="$1"
    local mm major minor
    mm=$(python_major_minor "$candidate") || return 1
    major="${mm%%.*}"
    minor="${mm#*.}"
    if [ "$major" -gt 3 ] || { [ "$major" -eq 3 ] && [ "$minor" -ge 11 ]; }; then
        return 0
    fi
    return 1
}

resolve_bootstrap_python() {
    local requested="${TERRAIN_PYTHON:-}"
    if [ -n "$requested" ]; then
        if [[ "$requested" == */* ]]; then
            printf '%s\n' "$requested"
        else
            command -v -- "$requested" 2>/dev/null || true
        fi
        return 0
    fi
    local candidate
    local fallback=""
    for name in python3 python3.14 python3.13 python3.12 python3.11; do
        candidate=$(command -v -- "$name" 2>/dev/null || true)
        if [ -n "$candidate" ] && python_is_runnable "$candidate"; then
            if [ -z "$fallback" ]; then
                fallback="$candidate"
            fi
            if python_meets_minimum "$candidate"; then
                printf '%s\n' "$candidate"
                return 0
            fi
        fi
    done
    if [ -n "$fallback" ]; then
        printf '%s\n' "$fallback"
    fi
}

python_is_runnable() {
    local candidate="$1"
    [ -x "$candidate" ] || return 1
    "$candidate" --version >/dev/null 2>&1
}

print_debian_venv_hint() {
    local py_mm="${1:-}"
    if [ -n "$py_mm" ]; then
        printf 'On Linux Mint / Ubuntu / Debian, install the matching venv package and retry:\n'
        printf '  sudo apt update && sudo apt install python%s-venv\n' "$py_mm"
    else
        printf 'On Linux Mint / Ubuntu / Debian, install python3-venv and retry:\n'
        printf '  sudo apt update && sudo apt install python3-venv\n'
    fi
    printf 'Alternatively, download the standalone Linux AppImage from GitHub Releases (no Python setup required).\n'
}

print_linux_qt_runtime_hint() {
    if ! command -v ldconfig >/dev/null 2>&1; then
        return 0
    fi
    if ! ldconfig -p 2>/dev/null | grep -q 'libxcb-cursor\.so\.0'; then
        printf '\nNote: libxcb-cursor0 was not found on this system (required by Qt 6 on X11 desktops such as Linux Mint).\n'
        printf 'If the GUI fails to start with an xcb plugin error, install it with:\n'
        printf '  sudo apt update && sudo apt install libxcb-cursor0\n'
    fi
}

project_environment_state() {
    if [ ! -d "$VENV_DIR" ]; then
        printf '%s\n' "missing"
    elif [ ! -x "$VENV_PYTHON" ]; then
        printf '%s\n' "unusable"
    elif python_is_runnable "$VENV_PYTHON"; then
        printf '%s\n' "runnable"
    else
        printf '%s\n' "unusable"
    fi
}

reset_v2_probe_state() {
    V2_HEALTHY=0
    V2_PROJECT_ENV_STATE="$(project_environment_state)"
    V2_SELECTED_PYTHON="$VENV_PYTHON"
    V2_PYTHON_VERSION="unavailable"
    V2_PYTHON_COMPATIBLE="unknown"
    V2_MINIMUM_PYTHON="3.11"
    V2_PROBE_ERROR=""
    V2_MISSING_MODULES=()
    V2_BROKEN_MODULES=()
    V2_IMPORT_STATUS=()
    V2_IMPORT_PACKAGE=()
    V2_IMPORT_DETAIL=()
    V2_IMPORT_VERSION=()
    V2_NATIVE_STATUS="unknown"
    V2_NATIVE_BACKEND="python"
    V2_NATIVE_VERSION=""
    V2_NATIVE_ABI=""
    V2_NATIVE_CAPS=""
    V2_NATIVE_DETAIL=""
}

collect_v2_probe() {
    reset_v2_probe_state

    if [ "$V2_PROJECT_ENV_STATE" != "runnable" ]; then
        return 1
    fi

    V2_PYTHON_VERSION=$("$V2_SELECTED_PYTHON" --version 2>&1) || V2_PYTHON_VERSION="unavailable"

    local probe_output
    if ! probe_output=$("$V2_SELECTED_PYTHON" -m "$V2_PROBE_MODULE" --probe 2>&1); then
        V2_PROBE_ERROR="V2 import probe could not run: $(printf '%s' "$probe_output" | tr '\n' ' ' | cut -c1-300)"
        return 1
    fi

    local record field_one field_two field_three field_four field_five
    while IFS=$'\t' read -r record field_one field_two field_three field_four field_five; do
        case "$record" in
            python_version)
                V2_PYTHON_VERSION="$field_one"
                ;;
            python_compatible)
                V2_PYTHON_COMPATIBLE="$field_one"
                ;;
            minimum_python)
                V2_MINIMUM_PYTHON="$field_one"
                ;;
            import)
                V2_IMPORT_STATUS["$field_one"]="$field_four"
                V2_IMPORT_PACKAGE["$field_one"]="$field_three"
                V2_IMPORT_VERSION["$field_one"]="$field_five"
                if [ "$field_four" = "missing" ]; then
                    V2_MISSING_MODULES+=("$field_one")
                elif [ "$field_four" = "broken" ]; then
                    V2_BROKEN_MODULES+=("$field_one")
                fi
                ;;
            detail)
                V2_IMPORT_DETAIL["$field_one"]="$field_two"
                ;;
            native)
                V2_NATIVE_STATUS="$field_one"
                V2_NATIVE_BACKEND="$field_two"
                V2_NATIVE_VERSION="$field_three"
                V2_NATIVE_ABI="$field_four"
                V2_NATIVE_CAPS="$field_five"
                ;;
            native_detail)
                V2_NATIVE_DETAIL="$field_one"
                ;;
            healthy)
                if [ "$field_one" = "yes" ]; then
                    V2_HEALTHY=1
                fi
                ;;
        esac
    done <<< "$probe_output"

    if [ "$V2_PROJECT_ENV_STATE" != "runnable" ]; then
        V2_HEALTHY=0
    fi
    return $((1 - V2_HEALTHY))
}

optional_compiler_status() {
    if command -v wine >/dev/null 2>&1 || command -v wine64 >/dev/null 2>&1; then
        printf '%s\n' "detected"
    else
        printf '%s\n' "not detected"
    fi
}

optional_vbsp_status() {
    local configured_path="${TERRAIN_VBSP:-}"
    if [ -n "$configured_path" ] && [ -f "$configured_path" ]; then
        printf '%s\n' "configured: $configured_path"
    else
        printf '%s\n' "not configured"
    fi
}

optional_rust_status() {
    if command -v cargo >/dev/null 2>&1 && command -v rustc >/dev/null 2>&1; then
        printf '%s\n' "detected"
    else
        printf '%s\n' "not detected"
    fi
}

print_native_status() {
    local backend_env="${MAPIRE_BACKEND:-auto}"
    printf '\nNative acceleration (optional in source checkout):\n'
    case "$V2_NATIVE_STATUS" in
        ok)
            printf '  mapire_native: OK (version: %s; abi: v%s' "${V2_NATIVE_VERSION:--}" "${V2_NATIVE_ABI:--}"
            if [ -n "$V2_NATIVE_CAPS" ] && [ "$V2_NATIVE_CAPS" != "-" ]; then
                printf '; capabilities: %s' "$V2_NATIVE_CAPS"
            fi
            printf ')\n'
            ;;
        disabled_by_env)
            printf '  mapire_native: DISABLED (MAPIRE_BACKEND=%s — Python fallback active)\n' "$backend_env"
            ;;
        broken)
            printf '  mapire_native: BROKEN'
            if [ -n "$V2_NATIVE_DETAIL" ]; then
                printf ' — %s' "$V2_NATIVE_DETAIL"
            fi
            printf '\n'
            ;;
        missing)
            printf '  mapire_native: NOT BUILT (Python fallback active — build with ./terrain.sh --build-native)\n'
            ;;
        *)
            printf '  mapire_native: NOT CHECKED (Python fallback active)\n'
            ;;
    esac
    printf '  Active backend: %s (MAPIRE_BACKEND=%s)\n' "$V2_NATIVE_BACKEND" "$backend_env"
    printf '  Rust toolchain (cargo): %s\n' "$(optional_rust_status)"
}

print_import_status() {
    local module_name="$1"
    local status="${V2_IMPORT_STATUS[$module_name]:-not checked}"
    local package_name="${V2_IMPORT_PACKAGE[$module_name]-}"
    if [ -z "$package_name" ] || [ "$package_name" = "-" ]; then
        package_name="$module_name"
    fi
    local version="${V2_IMPORT_VERSION[$module_name]:-}"
    local detail="${V2_IMPORT_DETAIL[$module_name]:-}"
    local label
    case "$status" in
        ok) label="OK" ;;
        missing) label="MISSING" ;;
        broken) label="BROKEN" ;;
        *) label="NOT CHECKED" ;;
    esac

    printf '  %s: %s' "$module_name" "$label"
    if [ "$module_name" != "ui" ] && [ "$package_name" != "project module" ]; then
        printf ' (package: %s' "$package_name"
        if [ -n "$version" ] && [ "$version" != "-" ]; then
            printf '; version: %s' "$version"
        fi
        printf ')'
    fi
    if [ -n "$detail" ] && [ "$status" = "broken" ]; then
        printf ' — import failed: %s' "$detail"
    fi
    printf '\n'
}

print_v2_environment_report() {
    local environment_state="$V2_PROJECT_ENV_STATE"
    local displayed_python_version="$V2_PYTHON_VERSION"
    if [ "$displayed_python_version" != "unavailable" ] && [[ "$displayed_python_version" != Python* ]]; then
        displayed_python_version="Python $displayed_python_version"
    fi
    printf '\nMapire environment\n\n'
    printf 'Repository:\n  %s\n\n' "$SCRIPT_DIR"
    printf 'Project environment:\n  %s\n  state: %s\n\n' "$VENV_DIR" "$environment_state"
    printf 'Selected interpreter:\n  %s\n  %s\n' "$V2_SELECTED_PYTHON" "$displayed_python_version"
    if [ "$environment_state" = "missing" ] || [ "$environment_state" = "unusable" ]; then
        local bootstrap_python
        bootstrap_python=$(resolve_bootstrap_python)
        if [ -n "$bootstrap_python" ] && [ -x "$bootstrap_python" ]; then
            local bootstrap_version
            bootstrap_version=$("$bootstrap_python" --version 2>&1 || true)
            printf 'Bootstrap interpreter (setup only):\n  %s\n  %s\n' "$bootstrap_python" "$bootstrap_version"
        else
            printf 'Bootstrap interpreter (setup only):\n  not found\n'
        fi
    fi
    if [ "$V2_PYTHON_COMPATIBLE" = "no" ]; then
        printf '  compatibility: incompatible (the repository requires Python %s+)\n' "$V2_MINIMUM_PYTHON"
    elif [ "$V2_PYTHON_COMPATIBLE" = "yes" ]; then
        printf '  compatibility: compatible; policy is Python %s+ syntax\n' "$V2_MINIMUM_PYTHON"
    else
        printf '  compatibility policy: Python %s+ syntax; current baseline verified on Python 3.14\n' "$V2_MINIMUM_PYTHON"
    fi
    printf '\n'

    printf 'V2 runtime:\n'
    print_import_status "PySide6"
    print_import_status "PIL"
    print_import_status "numpy"
    print_import_status "srctools"
    printf '\nV2 import:\n'
    print_import_status "ui"
    if [ -n "$V2_PROBE_ERROR" ]; then
        printf '  %s\n' "$V2_PROBE_ERROR"
    fi

    print_native_status
    printf '\nCompiler support (optional):\n  Wine: %s\n  VBSP: %s\n' "$(optional_compiler_status)" "$(optional_vbsp_status)"
    printf '\nResult:\n'
    if [ "$V2_HEALTHY" -eq 1 ]; then
        printf '  Environment is healthy for the V2 GUI.\n'
    elif [ "$environment_state" = "missing" ]; then
        printf '  Project environment is missing.\n'
    elif [ "$environment_state" = "unusable" ]; then
        printf '  Project environment Python is unusable.\n'
    elif [ "$V2_PYTHON_COMPATIBLE" = "no" ]; then
        printf '  Project environment Python is too old (requires Python %s+).\n' "$V2_MINIMUM_PYTHON"
    elif [ ${#V2_MISSING_MODULES[@]} -gt 0 ]; then
        printf '  Environment requires repair.\n'
    elif [ ${#V2_BROKEN_MODULES[@]} -gt 0 ] || [ -n "$V2_PROBE_ERROR" ]; then
        printf '  Environment has broken V2 imports.\n'
    else
        printf '  Environment is not healthy for the V2 GUI.\n'
    fi

    printf '\nNext command:\n'
    if [ "$V2_HEALTHY" -eq 1 ]; then
        printf '  ./terrain.sh --gui\n'
    elif [ "$environment_state" = "missing" ]; then
        printf '  ./terrain.sh --setup-v2\n'
    elif [ "$environment_state" = "unusable" ] || [ "$V2_PYTHON_COMPATIBLE" = "no" ]; then
        printf '  ./terrain.sh --recreate-v2  (explicit replacement)\n'
    else
        printf '  ./terrain.sh --repair-v2\n'
    fi
}

doctor_v2() {
    collect_v2_probe || true
    print_v2_environment_report
    if [ "$V2_HEALTHY" -eq 1 ]; then
        return 0
    fi
    return 1
}

require_v2_environment() {
    if collect_v2_probe; then
        printf 'Selected interpreter: %s (%s)\n' "$V2_SELECTED_PYTHON" "$V2_PYTHON_VERSION"
        return 0
    fi

    print_v2_environment_report
    printf '\nV2 launch blocked: the project environment is not healthy.\n'
    if [ "$V2_PROJECT_ENV_STATE" = "missing" ]; then
        printf 'Create it explicitly with:\n  ./terrain.sh --setup-v2\n'
    elif [ "$V2_PROJECT_ENV_STATE" = "unusable" ]; then
        printf 'The existing environment was not deleted. Try repair first; if it cannot run, explicitly replace it with:\n  ./terrain.sh --recreate-v2\n'
    else
        printf 'Repair it without deleting the environment with:\n  ./terrain.sh --repair-v2\n'
    fi
    return 1
}

run_pip_command() {
    local log_file="$1"
    shift
    local rc=0
    if [ -t 1 ] && command -v tee >/dev/null 2>&1; then
        set +e
        "$V2_SELECTED_PYTHON" -m pip "$@" 2>&1 | tee "$log_file"
        rc=${PIPESTATUS[0]}
        set -e
    else
        set +e
        "$V2_SELECTED_PYTHON" -m pip "$@" >"$log_file" 2>&1
        rc=$?
        set -e
    fi
    return "$rc"
}

format_concise_installer_output() {
    local raw_output="$1"
    local cleaned
    cleaned=$(printf '%s\n' "$raw_output" | sed '/^Traceback (most recent call last):/d' | tr '\n' ' ' | tr -s ' ')
    if [ ${#cleaned} -gt 500 ]; then
        printf '...%s\n' "${cleaned: -497}"
    else
        printf '%s\n' "$cleaned"
    fi
}

install_v2_requirements() {
    local log_file=""
    local install_output=""
    local pip_rc=0
    log_file=$(mktemp "${TMPDIR:-/tmp}/mapire-pip.XXXXXX" 2>/dev/null || printf '%s/mapire-pip.%s.log' "${TMPDIR:-/tmp}" "$$")

    printf 'Installing V2 runtime requirements from:\n  %s\n' "$V2_REQUIREMENTS_FILE"
    if ! run_pip_command "$log_file" install --disable-pip-version-check -r "$V2_REQUIREMENTS_FILE"; then
        pip_rc=$?
        install_output=$(cat "$log_file" 2>/dev/null || true)

        # Linux Mint / Ubuntu / Debian partial venvs often lack pip; try ensurepip automatically.
        if [[ "$install_output" == *"No module named pip"* ]] || [[ "$install_output" == *"No module named 'pip'"* ]]; then
            printf 'The project environment is missing pip; attempting to bootstrap pip via ensurepip...\n'
            local ensurepip_output=""
            if ensurepip_output=$("$V2_SELECTED_PYTHON" -m ensurepip --upgrade 2>&1); then
                if run_pip_command "$log_file" install --disable-pip-version-check -r "$V2_REQUIREMENTS_FILE"; then
                    install_output=$(cat "$log_file" 2>/dev/null || true)
                    rm -f -- "$log_file"
                    if [ ! -t 1 ] && [ -n "$install_output" ]; then
                        printf '%s\n' "$install_output"
                    fi
                    return 0
                fi
                pip_rc=$?
                install_output=$(cat "$log_file" 2>/dev/null || true)
            else
                install_output="${install_output}"$'\n'"${ensurepip_output}"
                local py_mm
                py_mm=$(python_major_minor "$V2_SELECTED_PYTHON" || true)
                printf 'Bootstrapping pip via ensurepip failed.\n'
                print_debian_venv_hint "$py_mm"
                printf 'After installing the venv package, recreate the environment with:\n  ./terrain.sh --recreate-v2\n'
            fi
        elif [[ "$install_output" == *"No matching distribution found"* ]]; then
            # Older distro ensurepip wheels can miss modern manylinux wheel tags; upgrade pip once and retry.
            printf 'Upgrading pip inside the project environment and retrying...\n'
            if "$V2_SELECTED_PYTHON" -m pip install --disable-pip-version-check --upgrade pip >/dev/null 2>&1; then
                if run_pip_command "$log_file" install --disable-pip-version-check -r "$V2_REQUIREMENTS_FILE"; then
                    install_output=$(cat "$log_file" 2>/dev/null || true)
                    rm -f -- "$log_file"
                    if [ ! -t 1 ] && [ -n "$install_output" ]; then
                        printf '%s\n' "$install_output"
                    fi
                    return 0
                fi
                pip_rc=$?
                install_output=$(cat "$log_file" 2>/dev/null || true)
            fi
        fi

        local concise_output
        concise_output=$(format_concise_installer_output "$install_output")
        rm -f -- "$log_file"
        printf 'V2 dependency installation failed (exit code %s).\n' "$pip_rc"
        printf 'Installer output (concise): %s\n' "$concise_output"
        printf 'The repository files were not modified; the project environment was retained for retry.\n'
        printf 'Retry with ./terrain.sh --repair-v2, or use an already prepared interpreter explicitly:\n  /path/to/python -m ui\n'
        return 1
    fi

    install_output=$(cat "$log_file" 2>/dev/null || true)
    rm -f -- "$log_file"
    if [ ! -t 1 ] && [ -n "$install_output" ]; then
        printf '%s\n' "$install_output"
    fi
    return 0
}

build_native_extension() {
    local optional_mode=0
    if [ "${1:-}" = "--optional" ]; then
        optional_mode=1
    fi

    if [ ! -f "$V2_NATIVE_MANIFEST" ]; then
        if [ "$optional_mode" -eq 1 ]; then
            return 0
        fi
        printf 'Native Rust crate manifest not found: %s\n' "$V2_NATIVE_MANIFEST" >&2
        return 1
    fi

    if ! command -v cargo >/dev/null 2>&1 || ! command -v rustc >/dev/null 2>&1; then
        if [ "$optional_mode" -eq 1 ]; then
            printf 'Rust toolchain (cargo/rustc) not detected; skipping optional mapire_native build (Python fallback active).\n'
            return 0
        fi
        printf 'Rust toolchain (cargo and rustc) is required to build mapire_native natively.\n' >&2
        printf 'Install Rust via https://rustup.rs/ (no Docker required) and retry ./terrain.sh --build-native.\n' >&2
        return 1
    fi

    local maturin_cmd=()
    if [ -x "$VENV_DIR/bin/maturin" ]; then
        maturin_cmd=("$VENV_DIR/bin/maturin")
    elif command -v maturin >/dev/null 2>&1; then
        maturin_cmd=("$(command -v maturin)")
    elif command -v uv >/dev/null 2>&1; then
        maturin_cmd=("uv" "tool" "run" "maturin")
    else
        printf 'Installing maturin into %s for native Rust build...\n' "$VENV_DIR"
        if ! "$V2_SELECTED_PYTHON" -m pip install --disable-pip-version-check "maturin>=1.7,<2.0"; then
            if [ "$optional_mode" -eq 1 ]; then
                printf 'Warning: could not install maturin; continuing with Python fallback.\n'
                return 0
            fi
            return 1
        fi
        maturin_cmd=("$VENV_DIR/bin/maturin")
    fi

    local wheel_dir
    wheel_dir=$(mktemp -d "${TMPDIR:-/tmp}/mapire-native-wheel.XXXXXX")
    printf 'Building native Rust extension mapire_native (release profile, no Docker)...\n'
    if ! "${maturin_cmd[@]}" build --release -m "$V2_NATIVE_MANIFEST" -i "$V2_SELECTED_PYTHON" --compatibility linux --out "$wheel_dir"; then
        rm -rf -- "$wheel_dir"
        if [ "$optional_mode" -eq 1 ]; then
            printf 'Warning: optional mapire_native build failed; continuing with Python fallback.\n'
            return 0
        fi
        printf 'mapire_native build failed.\n' >&2
        return 1
    fi

    if ! "$V2_SELECTED_PYTHON" -m pip install --disable-pip-version-check --force-reinstall --no-deps --find-links "$wheel_dir" --no-index mapire-native; then
        rm -rf -- "$wheel_dir"
        if [ "$optional_mode" -eq 1 ]; then
            printf 'Warning: failed to install built mapire_native wheel; continuing with Python fallback.\n'
            return 0
        fi
        return 1
    fi
    rm -rf -- "$wheel_dir"

    if ! "$V2_SELECTED_PYTHON" -c "from core.native_backend import require_native_backend; m = require_native_backend(); print(f'mapire_native ready: v{m.__version__} (abi v{m.ABI_VERSION}, profile={m.BUILD_PROFILE})')"; then
        if [ "$optional_mode" -eq 1 ]; then
            printf 'Warning: mapire_native verification failed; continuing with Python fallback.\n'
            return 0
        fi
        return 1
    fi
    return 0
}

setup_v2() {
    local state
    state="$(project_environment_state)"
    if [ "$state" = "unusable" ]; then
        printf 'The existing project environment is present but its Python is unusable.\n'
        printf 'No files were deleted. Use the explicit replacement action only if repair cannot be performed:\n  ./terrain.sh --recreate-v2\n'
        return 1
    fi

    if [ "$state" = "missing" ]; then
        local bootstrap_python
        bootstrap_python=$(resolve_bootstrap_python)
        if [ -z "$bootstrap_python" ] || [ ! -x "$bootstrap_python" ]; then
            printf 'No usable bootstrap Python 3 interpreter was found.\n'
            printf 'Set TERRAIN_PYTHON to an explicit Python 3.11+ interpreter and retry.\n'
            printf 'Alternatively, download the standalone Linux AppImage from GitHub Releases (no Python setup required).\n'
            return 1
        fi
        local bootstrap_version
        bootstrap_version=$("$bootstrap_python" --version 2>&1 || true)
        if ! python_meets_minimum "$bootstrap_python"; then
            printf 'Bootstrap interpreter is too old: %s (%s)\n' "$bootstrap_python" "$bootstrap_version"
            printf 'Mapire requires Python %s+.\n' "$V2_MINIMUM_PYTHON"
            printf 'Install Python 3.11+ (e.g. python3.12 and python3.12-venv) and set TERRAIN_PYTHON=/usr/bin/python3.12,\n'
            printf 'or download the standalone Linux AppImage from GitHub Releases (no Python setup required).\n'
            return 1
        fi
        printf 'Creating project environment with:\n  %s (%s)\n' "$bootstrap_python" "$bootstrap_version"
        local venv_output=""
        if ! venv_output=$("$bootstrap_python" -m venv "$VENV_DIR" 2>&1); then
            # Debian/Ubuntu/Linux Mint leaves a half-created venv directory without pip when python3-venv is missing.
            # Because the environment did not exist before this command, remove the broken partial directory cleanly.
            rm -rf -- "$VENV_DIR"
            local uv_recovered=0
            if command -v uv >/dev/null 2>&1; then
                if uv venv --python "$bootstrap_python" --seed "$VENV_DIR" >/dev/null 2>&1 && python_is_runnable "$VENV_PYTHON"; then
                    printf 'Created project environment via uv fallback (python3-venv was unavailable).\n'
                    uv_recovered=1
                else
                    rm -rf -- "$VENV_DIR"
                fi
            fi
            if [ "$uv_recovered" -ne 1 ]; then
                if [ -n "$venv_output" ]; then
                    printf '%s\n' "$venv_output"
                fi
                if [[ "$venv_output" == *"ensurepip"* ]] || [[ "$venv_output" == *"python3-venv"* ]] || [[ "$venv_output" == *"No module named venv"* ]] || [[ "$venv_output" == *"No module named 'venv'"* ]]; then
                    print_debian_venv_hint "$(python_major_minor "$bootstrap_python" || true)"
                fi
                printf 'Project environment creation failed; it is not presented as healthy.\n'
                return 1
            fi
        fi
        V2_SELECTED_PYTHON="$VENV_PYTHON"
    else
        V2_SELECTED_PYTHON="$VENV_PYTHON"
        printf 'Retaining existing project environment:\n  %s\n' "$VENV_DIR"
    fi

    if ! python_is_runnable "$V2_SELECTED_PYTHON"; then
        printf 'The project environment Python is not runnable after creation/repair.\n'
        printf 'No destructive recovery was attempted.\n'
        return 1
    fi
    if ! install_v2_requirements; then
        return 1
    fi
    if [ -f "$V2_NATIVE_MANIFEST" ] && [ "${MAPIRE_SKIP_NATIVE_BUILD:-0}" != "1" ]; then
        build_native_extension --optional || true
    fi
    printf '\nRunning the complete V2 runtime health check...\n'
    collect_v2_probe || true
    print_v2_environment_report
    if [ "$V2_HEALTHY" -ne 1 ]; then
        printf '\nSetup did not produce a healthy V2 environment; GUI launch is blocked.\n'
        return 1
    fi
    print_linux_qt_runtime_hint
    printf '\nV2 setup completed successfully.\n'
    return 0
}

repair_v2() {
    local state
    state="$(project_environment_state)"
    if [ "$state" = "missing" ]; then
        printf 'No project environment exists to repair.\n'
        printf 'Create it explicitly with:\n  ./terrain.sh --setup-v2\n'
        return 1
    fi
    if [ "$state" = "unusable" ]; then
        printf 'The existing project environment Python is unusable.\n'
        printf 'It was retained unchanged. Try:\n  ./terrain.sh --recreate-v2\n'
        return 1
    fi
    V2_SELECTED_PYTHON="$VENV_PYTHON"
    printf 'Repairing the existing project environment in place:\n  %s\n' "$VENV_DIR"
    if ! install_v2_requirements; then
        return 1
    fi
    if [ -f "$V2_NATIVE_MANIFEST" ] && [ "${MAPIRE_SKIP_NATIVE_BUILD:-0}" != "1" ]; then
        build_native_extension --optional || true
    fi
    printf '\nRunning the complete V2 runtime health check...\n'
    collect_v2_probe || true
    print_v2_environment_report
    if [ "$V2_HEALTHY" -ne 1 ]; then
        printf '\nRepair finished without a healthy V2 environment; GUI launch is blocked.\n'
        return 1
    fi
    printf '\nV2 repair completed successfully.\n'
    return 0
}

recreate_v2() {
    local state
    state="$(project_environment_state)"
    if [ "$state" = "missing" ]; then
        setup_v2
        return $?
    fi
    printf 'Explicitly replacing project environment:\n  %s\n' "$VENV_DIR"
    printf 'This is the only launcher action that removes the existing V2 environment.\n'
    rm -rf -- "$VENV_DIR"
    setup_v2
}

# ═══════════════════════════════════════════════════════════════════════════
# HELP FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

show_help() {
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}              ${BOLD}${CYAN}HELP & USAGE${NC}                                 ${CYAN}║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════╝${NC}"
    echo ""
    
    echo -e "${BOLD}Usage:${NC}"
    echo -e "  ${WHITE}./terrain.sh [OPTIONS]${NC}"
    echo ""
    
    echo -e "${BOLD}Options:${NC}"
    echo -e "  ${WHITE}--version${NC}              Show V2 release identity and source commit"
    echo -e "  ${WHITE}--gui${NC}                 Launch the V2 desktop application"
    echo -e "  ${WHITE}--compile [ARGS]${NC}       Compile VMF or project via source.compiler (use --compile --help)"
    echo -e "  ${WHITE}--doctor${NC}               Read-only V2 environment diagnosis"
    echo -e "  ${WHITE}--setup-v2${NC}             Create or repair the V2 environment"
    echo -e "  ${WHITE}--repair-v2${NC}            Repair the existing V2 environment in place"
    echo -e "  ${WHITE}--recreate-v2${NC}          Explicitly replace the V2 environment"
    echo -e "  ${WHITE}--setup${NC}                Alias for --setup-v2"
    echo -e "  ${WHITE}--smoke-v2${NC}             Run bounded offline V2 release smoke"
    echo -e "  ${WHITE}--build-native${NC}         Build & install native Rust extension (mapire_native) in .venv"
    echo -e "  ${WHITE}--build-appimage [ARGS]${NC} Build standalone Linux x86_64 AppImage in dist/"
    echo -e "  ${WHITE}--synthetic-test-v2 [ARGS]${NC} Run isolated synthetic external-tester harness"
    echo -e "  ${WHITE}--runtime-smoke-v2 [ARGS]${NC} Run optional bounded local Empires runtime smoke"
    echo -e "  ${WHITE}--manual-client-test-v2 [ARGS]${NC} Prepare bounded manual client/spawn test"
    echo -e "  ${WHITE}--text-client-test-v2 [ARGS]${NC} Automatically launch text client and verify team/class/spawn"
    echo -e "  ${WHITE}--help${NC}                 Show this help"
    echo ""
    
    echo ""
    
    echo -e "${BOLD}CLI Arguments (passed to Python script):${NC}"
    echo -e "  ${WHITE}--repeat N${NC}             Repeat public workflow cycles (1-100)"
    echo -e "  ${WHITE}--random-cases N --seed N${NC} Run deterministic public-control cases"
    echo -e "  ${WHITE}--with-real-vbsp${NC}       Opt in to configured real Wine/VBSP"
    echo -e "  ${WHITE}--scenario quick|full${NC}  Select synthetic scenario set"
    echo -e "  ${WHITE}--output PATH${NC}          External report/artifact directory"
    echo -e "  ${WHITE}Compile args:${NC}            <TARGET.vmf|PROJECT.json> --profile quick_hdr|fast_draft|final_hdr"
    echo -e "                           --vbsp-only --game PATH --compiler PATH --baseline-vmf PATH --json"
    echo -e "  ${WHITE}Runtime smoke args:${NC}      --dry-run --output PATH --timeout SEC"
    echo -e "                           --keep-artifacts --server PATH --game PATH"
    echo -e "                           --compiler PATH --launcher ARG --run-id ID"
    echo ""
    
    echo -e "${BOLD}Requirements:${NC}"
    echo -e "  ${DIM}• $(release_metadata_value product_name)${NC}"
    echo -e "  ${DIM}• Python 3.11+ syntax; Python 3.14 is verified for the current baseline${NC}"
    echo -e "  ${DIM}• V2 runtime: PySide6, Pillow, NumPy, srctools (installed by --setup-v2)${NC}"
    echo -e "  ${DIM}• Wine/Proton and VBSP are optional and only needed for compile workflows${NC}"
    echo -e "  ${DIM}• X11/Wayland display server (for GUI)${NC}"
    echo ""
    echo -e "${BOLD}Environment policy:${NC}"
    echo -e "  ${DIM}• V2 always launches with the project-local $VENV_DIR interpreter.${NC}"
    echo -e "  ${DIM}• A global Python is used only to create the environment when explicitly selected/found.${NC}"
    echo -e "  ${DIM}• Set TERRAIN_PYTHON=/path/to/python for an explicit setup interpreter.${NC}"
    echo -e "  ${DIM}• Missing imports are listed by import name and package name (PIL → Pillow).${NC}"
    echo -e "  ${DIM}• Offline installer failures retain the environment and show the retry command.${NC}"
    echo -e "  ${DIM}• --smoke-v2 uses only an external temporary directory; Wine/VBSP are optional.${NC}"
    echo -e "  ${DIM}• --synthetic-test-v2 tests an extracted release and writes reports outside the repository.${NC}"
    echo -e "  ${DIM}• --runtime-smoke-v2 is optional, dedicated-server-only, loopback/LAN, bounded, and cleans its unique BSP.${NC}"
    echo -e "  ${DIM}• --manual-client-test-v2 uses only the isolated native test server, a private LAN bind, and exact run-owned cleanup.${NC}"
    echo -e "  ${DIM}• --text-client-test-v2 starts the installed real text client after map load and stops both processes after direct spawn evidence or timeout.${NC}"
    echo ""
    
    wait_enter
}

# ═══════════════════════════════════════════════════════════════════════════
# ACTION FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

run_v2_gui() {
    echo -e "${DIM}Launching Mapire...${NC}"
    echo ""

    if ! require_v2_environment; then
        return 1
    fi

    echo ""
    echo -e "${GREEN}Starting Mapire application...${NC}"
    echo ""

    local exit_code=0
    if "$V2_SELECTED_PYTHON" -m ui "$@"; then
        exit_code=0
    else
        exit_code=$?
    fi
    echo ""
    if [ $exit_code -eq 0 ]; then
        print_success "GUI closed"
    else
        print_error "V2 GUI exited with code $exit_code"
        print_info "The environment passed imports; inspect the GUI stderr above or run the direct diagnostic path."
        print_linux_qt_runtime_hint
    fi
    return $exit_code
}

run_build_native() {
    echo -e "${DIM}Building native Rust extension (mapire_native)...${NC}"
    echo ""
    if ! require_v2_environment; then
        return 1
    fi
    build_native_extension
}

run_build_appimage() {
    echo -e "${DIM}Building standalone Linux AppImage...${NC}"
    echo ""
    if ! require_v2_environment; then
        return 1
    fi
    if ! "$V2_SELECTED_PYTHON" -c "from core.native_backend import require_native_backend; require_native_backend()" >/dev/null 2>&1; then
        if [ -f "$V2_NATIVE_MANIFEST" ] && command -v cargo >/dev/null 2>&1; then
            build_native_extension || return 1
        fi
    fi
    "$V2_SELECTED_PYTHON" "$SCRIPT_DIR/build_appimage.py" "$@"
}

run_compile() {
    local wants_json=0
    local arg
    for arg in "$@"; do
        if [ "$arg" = "--json" ]; then
            wants_json=1
            break
        fi
    done

    if [ "$wants_json" -eq 1 ]; then
        if ! collect_v2_probe; then
            require_v2_environment >&2 || true
            return 1
        fi
    else
        if ! require_v2_environment; then
            return 1
        fi
    fi

    PYTHONDONTWRITEBYTECODE=1 "$V2_SELECTED_PYTHON" -B -m source.compiler "$@"
}

run_setup() {
    setup_v2
}

run_release_smoke() {
    echo -e "${DIM}Running the bounded offline V2 release smoke...${NC}"
    echo ""
    if ! require_v2_environment; then
        return 1
    fi
    "$V2_SELECTED_PYTHON" -m tools.release_smoke
}

run_synthetic_test_v2() {
    echo -e "${DIM}Running isolated V2 synthetic tester harness...${NC}"
    echo ""
    if ! require_v2_environment; then
        return 2
    fi
    QT_QPA_PLATFORM="${QT_QPA_PLATFORM:-offscreen}" PYTHONDONTWRITEBYTECODE=1 "$V2_SELECTED_PYTHON" -B -m tools.synthetic_tester "$@"
}

run_runtime_smoke_v2() {
    echo -e "${DIM}Running optional bounded local Empires runtime smoke...${NC}"
    echo ""
    if ! require_v2_environment; then
        return 2
    fi
    PYTHONDONTWRITEBYTECODE=1 "$V2_SELECTED_PYTHON" -B -m tools.runtime_smoke "$@"
}

run_manual_client_test_v2() {
    echo -e "${DIM}Preparing bounded manual Empires client test...${NC}"
    echo ""
    if ! require_v2_environment; then
        return 2
    fi
    PYTHONDONTWRITEBYTECODE=1 "$V2_SELECTED_PYTHON" -B -m tools.manual_client_test "$@"
}

run_text_client_test_v2() {
    echo -e "${DIM}Running bounded automatic Empires text-client test...${NC}"
    echo ""
    if ! require_v2_environment; then
        return 2
    fi
    PYTHONDONTWRITEBYTECODE=1 "$V2_SELECTED_PYTHON" -B -m tools.manual_client_test --text-client "$@"
}

# ═══════════════════════════════════════════════════════════════════════════
# ARGUMENT PARSING
# ═══════════════════════════════════════════════════════════════════════════

parse_args() {
    while [ $# -gt 0 ]; do
        case "$1" in
            --version)
                show_version
                exit 0
                ;;
            --gui)
                shift
                run_v2_gui "$@"
                exit $?
                ;;
            --compile)
                shift
                run_compile "$@"
                exit $?
                ;;
            --doctor)
                doctor_v2
                exit $?
                ;;
            --setup|--setup-v2)
                run_setup
                exit $?
                ;;
            --repair-v2)
                repair_v2
                exit $?
                ;;
            --recreate-v2)
                recreate_v2
                exit $?
                ;;
            --smoke-v2)
                run_release_smoke
                exit $?
                ;;
            --build-native)
                run_build_native
                exit $?
                ;;
            --build-appimage)
                shift
                run_build_appimage "$@"
                exit $?
                ;;
            --synthetic-test-v2)
                shift
                run_synthetic_test_v2 "$@"
                exit $?
                ;;
            --runtime-smoke-v2)
                shift
                run_runtime_smoke_v2 "$@"
                exit $?
                ;;
            --manual-client-test-v2)
                shift
                run_manual_client_test_v2 "$@"
                exit $?
                ;;
            --text-client-test-v2)
                shift
                run_text_client_test_v2 "$@"
                exit $?
                ;;
            --help|-h)
                show_help
                exit 0
                ;;
            *)
                print_error "Unknown option: $1"
                echo "Use --help for usage information"
                exit 1
                ;;
        esac
        shift
    done
}

# ═══════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ═══════════════════════════════════════════════════════════════════════════

main() {
    if [ $# -gt 0 ]; then
        parse_args "$@"
        exit $?
    fi
    
    # The documented no-argument path is the current V2 application.
    run_v2_gui
}

main "$@"
