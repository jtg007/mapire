#!/bin/bash
#
# terrain.sh - Mapire launcher
# The default GUI is the current V2 application; legacy V1 remains explicit.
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
V1_REQUIREMENTS_FILE="$SCRIPT_DIR/config/requirements-v1.txt"
RELEASE_METADATA_FILE="$SCRIPT_DIR/config/release.json"
RELEASE_MANIFEST_FILE="$SCRIPT_DIR/release/manifest.json"
V2_PROBE_MODULE="tools.v2_environment"
OUTPUT_DIR="output"
LAST_VMF="$OUTPUT_DIR/terrain.vmf"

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

PROTON_PATH=""
V2_HEALTHY=0
V2_PROJECT_ENV_STATE="missing"
V2_SELECTED_PYTHON="$VENV_PYTHON"
V2_PYTHON_VERSION="unavailable"
V2_PYTHON_COMPATIBLE="unknown"
V2_PROBE_ERROR=""
V2_MISSING_MODULES=()
V2_BROKEN_MODULES=()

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

ask_question() {
    local prompt="$1"
    local default="$2"
    echo -ne "${CYAN}${prompt}${NC}"
    if [ -n "$default" ]; then
        echo -ne " ${DIM}[$default]${NC}"
    fi
    echo -n ": "
    read -r answer
    echo "$answer"
}

ask_yes_no() {
    local prompt="$1"
    local default="${2:-n}"
    local yn=""
    while true; do
        echo -ne "${CYAN}${prompt}${NC} ${DIM}[${default,,}/${default^^}]${NC}: " >&2
        read -r yn
        yn="${yn:-$default}"
        case "$yn" in
            [Yy]*) echo "yes"; return 0 ;;
            [Nn]*) echo "no"; return 0 ;;
        esac
        echo -e "${YELLOW}Please answer yes or no${NC}" >&2
    done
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
    command -v python3 2>/dev/null || true
}

python_is_runnable() {
    local candidate="$1"
    [ -x "$candidate" ] || return 1
    "$candidate" --version >/dev/null 2>&1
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
    V2_PROBE_ERROR=""
    V2_MISSING_MODULES=()
    V2_BROKEN_MODULES=()
    V2_IMPORT_STATUS=()
    V2_IMPORT_PACKAGE=()
    V2_IMPORT_DETAIL=()
    V2_IMPORT_VERSION=()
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
        printf '  compatibility: incompatible (the repository uses Python 3.10+ syntax)\n'
    elif [ "$V2_PYTHON_COMPATIBLE" = "yes" ]; then
        printf '  compatibility: compatible; policy is Python 3.10+ syntax\n'
    else
        printf '  compatibility policy: Python 3.10+ syntax; current baseline verified on Python 3.14.7\n'
    fi
    printf '\n'

    printf 'V2 runtime:\n'
    print_import_status "PySide6"
    print_import_status "PIL"
    print_import_status "numpy"
    printf '\nV2 import:\n'
    print_import_status "ui"
    if [ -n "$V2_PROBE_ERROR" ]; then
        printf '  %s\n' "$V2_PROBE_ERROR"
    fi

    printf '\nCompiler support (optional):\n  Wine: %s\n  VBSP: %s\n' "$(optional_compiler_status)" "$(optional_vbsp_status)"
    printf '\nResult:\n'
    if [ "$V2_HEALTHY" -eq 1 ]; then
        printf '  Environment is healthy for the V2 GUI.\n'
    elif [ "$environment_state" = "missing" ]; then
        printf '  Project environment is missing.\n'
    elif [ "$environment_state" = "unusable" ]; then
        printf '  Project environment Python is unusable.\n'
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
    elif [ "$environment_state" = "unusable" ]; then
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

install_v2_requirements() {
    local install_output
    printf 'Installing V2 runtime requirements from:\n  %s\n' "$V2_REQUIREMENTS_FILE"
    if ! install_output=$("$V2_SELECTED_PYTHON" -m pip install --disable-pip-version-check -r "$V2_REQUIREMENTS_FILE" 2>&1); then
        local concise_output
        concise_output=$(printf '%s' "$install_output" | tr '\n' ' ' | tr -s ' ' | cut -c1-500)
        printf 'V2 dependency installation failed.\n'
        printf 'Installer output (concise): %s\n' "$concise_output"
        printf 'The repository files were not modified; the project environment was retained for retry.\n'
        printf 'Retry with ./terrain.sh --repair-v2, or use an already prepared interpreter explicitly:\n  /path/to/python -m ui\n'
        return 1
    fi
    if [ -n "$install_output" ]; then
        printf '%s\n' "$install_output"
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
            printf 'Set TERRAIN_PYTHON to an explicit interpreter and retry.\n'
            return 1
        fi
        printf 'Creating project environment with:\n  %s\n' "$bootstrap_python"
        if ! "$bootstrap_python" -m venv "$VENV_DIR"; then
            printf 'Project environment creation failed; it is not presented as healthy.\n'
            return 1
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
    printf '\nRunning the complete V2 runtime health check...\n'
    collect_v2_probe || true
    print_v2_environment_report
    if [ "$V2_HEALTHY" -ne 1 ]; then
        printf '\nSetup did not produce a healthy V2 environment; GUI launch is blocked.\n'
        return 1
    fi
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
        return setup_v2
    fi
    printf 'Explicitly replacing project environment:\n  %s\n' "$VENV_DIR"
    printf 'This is the only launcher action that removes the existing V2 environment.\n'
    rm -rf -- "$VENV_DIR"
    setup_v2
}

check_project_python() {
    local state
    state="$(project_environment_state)"
    if [ "$state" = "runnable" ]; then
        V2_SELECTED_PYTHON="$VENV_PYTHON"
        return 0
    fi
    printf 'Project environment is not runnable.\n'
    printf 'Use ./terrain.sh --setup-v2 before this legacy/CLI/compile path.\n'
    return 1
}

check_legacy_runtime() {
    if ! check_project_python; then
        return 1
    fi

    local missing_modules=()
    local module_name
    for module_name in PySide6 numpy PIL vmflib pyqtgraph OpenGL; do
        case "$module_name" in
            PySide6) "$V2_SELECTED_PYTHON" -c 'import PySide6' >/dev/null 2>&1 || missing_modules+=("PySide6") ;;
            numpy) "$V2_SELECTED_PYTHON" -c 'import numpy' >/dev/null 2>&1 || missing_modules+=("numpy") ;;
            PIL) "$V2_SELECTED_PYTHON" -c 'import PIL' >/dev/null 2>&1 || missing_modules+=("PIL (package: Pillow)") ;;
            vmflib) "$V2_SELECTED_PYTHON" -c 'import vmflib' >/dev/null 2>&1 || missing_modules+=("vmflib") ;;
            pyqtgraph) "$V2_SELECTED_PYTHON" -c 'import pyqtgraph' >/dev/null 2>&1 || missing_modules+=("pyqtgraph") ;;
            OpenGL) "$V2_SELECTED_PYTHON" -c 'import OpenGL' >/dev/null 2>&1 || missing_modules+=("OpenGL (package: PyOpenGL)") ;;
        esac
    done
    if [ ${#missing_modules[@]} -gt 0 ]; then
        printf 'Legacy V1 runtime is incomplete. Missing modules:\n'
        printf '  %s\n' "${missing_modules[@]}"
        printf 'Install the legacy-only extras explicitly with:\n  %s -m pip install -r %s\n' "$V2_SELECTED_PYTHON" "$V1_REQUIREMENTS_FILE"
        return 1
    fi
    return 0
}

setup_legacy() {
    if ! check_project_python; then
        return 1
    fi
    local install_output
    printf 'Installing legacy V1-only extras from:\n  %s\n' "$V1_REQUIREMENTS_FILE"
    if ! install_output=$("$V2_SELECTED_PYTHON" -m pip install --disable-pip-version-check -r "$V1_REQUIREMENTS_FILE" 2>&1); then
        local concise_output
        concise_output=$(printf '%s' "$install_output" | tr '\n' ' ' | tr -s ' ' | cut -c1-500)
        printf 'Legacy dependency installation failed.\n'
        printf 'Installer output (concise): %s\n' "$concise_output"
        printf 'The repository files were not modified; the project environment was retained for retry.\n'
        return 1
    fi
    if ! check_legacy_runtime; then
        return 1
    fi
    printf 'Legacy V1 extras are ready.\n'
    return 0
}

# ═══════════════════════════════════════════════════════════════════════════
# SYSTEM PROBE
# ═══════════════════════════════════════════════════════════════════════════

check_python3() {
    if command -v python3 &>/dev/null; then
        local version
        version=$(python3 -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")') || return 1
        echo "✓ Python 3 found (v$version)"
        return 0
    else
        echo "✗ Python 3 not found"
        return 1
    fi
}

check_display() {
    if [ -n "$DISPLAY" ] || [ -n "$WAYLAND_DISPLAY" ]; then
        echo "✓ Display available (GUI supported)"
        return 0
    else
        echo "⚠ No display detected (GUI disabled)"
        return 1
    fi
}

find_proton_installations() {
    local proton_paths=()
    
    _find_steam_libraries() {
        local steam_base="$1"
        local libraries=("$steam_base")
        
        local vdf_file="$steam_base/steamapps/libraryfolders.vdf"
        if [ -f "$vdf_file" ]; then
            while IFS= read -r line; do
                if [[ "$line" == *'"path"'* ]]; then
                    local lib_path
                    # Extract the path using bash regex
                    if [[ "$line" =~ \"path\"[[:space:]]*\"([^\"]*)\" ]]; then
                        lib_path="${BASH_REMATCH[1]}"
                        lib_path="${lib_path/~/$HOME}"
                        if [ -d "$lib_path" ]; then
                            libraries+=("$lib_path")
                        fi
                    fi
                fi
            done < "$vdf_file"
        fi
        
        printf '%s\n' "${libraries[@]}"
    }
    
    _check_proton_in_library() {
        local library_path="$1"
        local proton_dir=""
        local proton_name=""
        
        if [ -d "$library_path/steamapps/common" ]; then
            for proton_dir in "$library_path/steamapps/common"/Proton* \
                              "$library_path/steamapps/common"/proton*; do
                if [ -d "$proton_dir" ] && [ -f "$proton_dir/proton" ]; then
                    proton_name=$(basename "$proton_dir")
                    proton_paths+=("$proton_name|$proton_dir|$proton_dir/proton")
                fi
            done
        fi
        
        if [ -d "$library_path/steamapps/compatibilitytools.d" ]; then
            for proton_dir in "$library_path/steamapps/compatibilitytools.d"/*; do
                if [ -d "$proton_dir" ] && [ -f "$proton_dir/proton" ]; then
                    proton_name=$(basename "$proton_dir")
                    if [[ ! " ${proton_paths[*]} " =~ \ ${proton_name}\| ]]; then
                        proton_paths+=("$proton_name|$proton_dir|$proton_dir/proton")
                    fi
                fi
            done
        fi
        
        if [ -d "$library_path/steamapps/compatibility" ]; then
            for proton_dir in "$library_path/steamapps/compatibility"/proton*; do
                if [ -d "$proton_dir" ] && [ -f "$proton_dir/proton" ]; then
                    proton_name=$(basename "$proton_dir" | sed 's/_/ /g')
                    if [[ ! " ${proton_paths[*]} " =~ \ ${proton_name}\| ]]; then
                        proton_paths+=("$proton_name|$proton_dir|$proton_dir/proton")
                    fi
                fi
            done
        fi
    }
    
    _check_system_proton() {
        local system_paths=(
            "/usr/share/steam/compatibilitytools.d"
            "/usr/local/share/steam/compatibilitytools.d"
            "/opt/steam/compatibilitytools.d"
            "$HOME/.local/share/steam/compatibilitytools.d"
            "/usr/share/proton"
            "/usr/local/share/proton"
            "/opt/proton"
        )
        
        for sys_path in "${system_paths[@]}"; do
            if [ -d "$sys_path" ]; then
                for subdir in "$sys_path"/*; do
                    if [ -d "$subdir" ] && [ -f "$subdir/proton" ]; then
                        local proton_name
                        proton_name=$(basename "$subdir")
                        if [[ ! " ${proton_paths[*]} " =~ \ ${proton_name}\| ]]; then
                            proton_paths+=("System: $proton_name|$subdir|$subdir/proton")
                        fi
                    fi
                done
            fi
        done
    }
    
    local steam_base_paths=(
        "$HOME/.steam/steam"
        "$HOME/.steam/steam/steamapps"
        "$HOME/.local/share/Steam"
        "$HOME/.local/share/Steam/steamapps"
        "$HOME/.steam/debian-installation"
        "$HOME/.steam/debian-installation/steamapps"
    )
    
    local all_libraries=()
    for steam_base in "${steam_base_paths[@]}"; do
        if [ -d "$steam_base" ]; then
            local library_root
            library_root=$(dirname "$steam_base") || continue
            if [[ ! " ${all_libraries[*]} " =~ \ ${library_root}\  ]]; then
                all_libraries+=("$library_root")
                while IFS= read -r lib; do
                    if [ -n "$lib" ] && [[ ! " ${all_libraries[*]} " =~ \ ${lib}\  ]]; then
                        all_libraries+=("$lib")
                    fi
                done < <(_find_steam_libraries "$library_root")
            fi
        fi
    done
    
    for library in "${all_libraries[@]}"; do
        _check_proton_in_library "$library"
    done
    
    _check_system_proton
    
    if [ ${#proton_paths[@]} -gt 0 ]; then
        printf '%s\n' "${proton_paths[@]}" | sort -u
    fi
}

check_wine_proton() {
    local proton_list
    proton_list=$(find_proton_installations)
    
    if [ -n "$proton_list" ]; then
        echo "✓ Found Proton installations:"
        echo "$proton_list" | while IFS='|' read -r name path bin; do
            echo "  • $name"
        done
        return 0
    else
        echo "⚠ No Proton found (compile disabled)"
        return 1
    fi
}

select_proton() {
    local proton_list
    proton_list=$(find_proton_installations)
    local options=()
    local index=1
    
    while IFS='|' read -r name path bin; do
        if [ -n "$name" ]; then
            options+=("$name|$path|$bin")
            echo "  [$index] $name"
            ((index++))
        fi
    done <<< "$proton_list"
    
    if [ ${#options[@]} -eq 0 ]; then
        print_error "No Proton installations found!"
        return 1
    fi
    
    echo ""
    local choice
    choice=$(ask_question "Select Proton version" "1")
    
    if [ -z "$choice" ]; then
        choice=1
    fi
    
    local selected_index=$((choice - 1))
    if [ "$selected_index" -ge 0 ] && [ "$selected_index" -lt ${#options[@]} ]; then
        local selected="${options[$selected_index]}"
        PROTON_PATH=$(echo "$selected" | cut -d'|' -f3)
        print_success "Selected: $(echo "$selected" | cut -d'|' -f1)"
        return 0
    else
        print_error "Invalid selection"
        return 1
    fi
}

ensure_proton() {
    if [ -n "$PROTON_PATH" ] && [ -f "$PROTON_PATH" ]; then
        return 0
    fi
    
    local proton_list
    proton_list=$(find_proton_installations)
    if [ -z "$proton_list" ]; then
        print_error "No Proton installations found!"
        print_info "Install Proton via Steam (Settings > Compatibility > Tools)"
        return 1
    fi
    
    echo ""
    print_info "Select Proton version for VBSP compilation:"
    echo ""
    select_proton
    return $?
}

probe_system() {
    echo -e "${DIM}Checking system...${NC}"
    echo ""

    local bootstrap_python
    bootstrap_python=$(resolve_bootstrap_python)
    local python_ok=0
    if [ -n "$bootstrap_python" ] && python_is_runnable "$bootstrap_python"; then
        echo "✓ Bootstrap Python found: $bootstrap_python"
    else
        echo "✗ Bootstrap Python not found"
        python_ok=1
    fi

    check_display || true
    check_wine_proton || true
    echo ""

    if [ $python_ok -ne 0 ]; then
        print_error "Python 3 is required but not found!"
        print_info "Install Python 3 and its venv module, or set TERRAIN_PYTHON to an explicit interpreter."
        return 1
    fi
    return 0
}

# ═══════════════════════════════════════════════════════════════════════════
# MENU FUNCTIONS
# ═══════════════════════════════════════════════════════════════════════════

show_main_menu() {
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}              ${BOLD}${CYAN}TERRAIN GENERATOR${NC}                           ${CYAN}║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════╝${NC}"
    echo ""
    
    local display_ok=0
    if [ -n "$DISPLAY" ] || [ -n "$WAYLAND_DISPLAY" ]; then
        display_ok=1
    fi
    
    echo -e "  ${WHITE}[1]${NC}  ${BOLD}V2 GUI${NC}           Current terrain workflow application"
    [ $display_ok -eq 0 ] && echo -e "                      ${DIM}(display required)${NC}"
    echo -e "  ${WHITE}[2]${NC}  ${BOLD}Legacy CLI${NC}       Legacy command-line terrain generation"
    echo -e "  ${WHITE}[3]${NC}  ${BOLD}Compile VMF${NC}      Legacy standalone compile helper"
    echo ""
    echo -e "  ${WHITE}[4]${NC}  ${BOLD}Legacy V1 GUI${NC}   Retained legacy application"
    echo -e "  ${WHITE}[5]${NC}  ${BOLD}Setup/Repair${NC}    Create or repair the V2 environment"
    echo -e "  ${WHITE}[6]${NC}  ${BOLD}Help${NC}            Usage information"
    echo ""
    echo -e "  ${WHITE}[Q]${NC}  ${BOLD}Quit${NC}"
    echo ""
    
    echo -ne "${CYAN}Select option${NC}: "
    read -r choice
    echo ""
    
    case "$choice" in
        1) 
            if [ $display_ok -eq 0 ]; then
                print_error "GUI requires a display. Start a desktop session or use X forwarding."
                wait_enter
                return 0
            fi
            run_v2_gui
            ;;
        2) show_cli_menu ;;
        3) run_compile ;;
        4) run_legacy_gui ;;
        5) run_setup ;;
        6) show_help ;;
        Q|q) 
            echo -e "${DIM}Goodbye!${NC}"
            exit 0
            ;;
        *) 
            print_error "Invalid option: $choice"
            wait_enter
            ;;
    esac
    
    return 0
}

show_cli_menu() {
    echo -e "${CYAN}╔══════════════════════════════════════════════════════════╗${NC}"
    echo -e "${CYAN}║${NC}              ${BOLD}${CYAN}CLI TERRAIN GENERATION${NC}                      ${CYAN}║${NC}"
    echo -e "${CYAN}╚══════════════════════════════════════════════════════════╝${NC}"
    echo ""
    
    echo -e "  Generating terrain with custom options..."
    echo ""
    run_cli
}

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
    echo -e "  ${WHITE}--legacy-gui${NC}          Launch the retained legacy V1 GUI"
    echo -e "  ${WHITE}--cli [ARGS]${NC}           CLI mode (optional args)"
    echo -e "  ${WHITE}--compile [VMF]${NC}        Compile VMF to BSP"
    echo -e "  ${WHITE}--doctor${NC}               Read-only V2 environment diagnosis"
    echo -e "  ${WHITE}--setup-v2${NC}             Create or repair the V2 environment"
    echo -e "  ${WHITE}--repair-v2${NC}            Repair the existing V2 environment in place"
    echo -e "  ${WHITE}--recreate-v2${NC}          Explicitly replace the V2 environment"
    echo -e "  ${WHITE}--setup${NC}                Alias for --setup-v2"
    echo -e "  ${WHITE}--setup-legacy${NC}         Install explicit V1-only compatibility extras"
    echo -e "  ${WHITE}--smoke-v2${NC}             Run bounded offline V2 release smoke"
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
    echo -e "  ${WHITE}--seed N${NC}               Random seed for noise"
    echo -e "  ${WHITE}--tiles-x N${NC}            Tiles in X direction"
    echo -e "  ${WHITE}--tiles-y N${NC}            Tiles in Y direction"
    echo -e "  ${WHITE}--skip-erosion${NC}         Skip hydraulic erosion"
    echo -e "  ${WHITE}--export-heightmap${NC}      Save heightmap PNG"
    echo -e "  ${WHITE}Runtime smoke args:${NC}      --dry-run --output PATH --timeout SEC"
    echo -e "                           --keep-artifacts --server PATH --game PATH"
    echo -e "                           --compiler PATH --launcher ARG --run-id ID"
    echo ""
    
    echo -e "${BOLD}CLI Examples:${NC}"
    echo -e "  ${DIM}./terrain.sh --cli${NC}                     Interactive CLI"
    echo -e "  ${DIM}./terrain.sh --cli --seed 42${NC}           Terrain with seed 42"
    echo -e "  ${DIM}./terrain.sh --cli --tiles-x 24 --tiles-y 20${NC}"
    echo ""
    
    echo -e "${BOLD}Requirements:${NC}"
    echo -e "  ${DIM}• $(release_metadata_value product_name)${NC}"
    echo -e "  ${DIM}• Python 3.10+ syntax; Python 3.14.7 is verified for the current baseline${NC}"
    echo -e "  ${DIM}• V2 runtime: PySide6, Pillow, NumPy (installed by --setup-v2)${NC}"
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
    if "$V2_SELECTED_PYTHON" -m ui; then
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
    fi
    return $exit_code
}

run_legacy_gui() {
    echo -e "${DIM}Launching legacy V1 GUI...${NC}"
    if ! check_legacy_runtime; then
        return 1
    fi
    "$V2_SELECTED_PYTHON" tools/terrain_generator.py
}

run_cli() {
    local extra_args=()
    while [ $# -gt 0 ]; do
        extra_args+=("$1")
        shift
    done
    
    echo -e "${DIM}CLI Terrain Generation${NC}"
    echo ""
    
    if ! check_legacy_runtime; then
        return 1
    fi
    
    echo ""
    
    local cmd=("$VENV_PYTHON" tools/generate_organic_vmf.py)
    
    echo -e "${GREEN}Generating terrain with custom options...${NC}"
    
    if [ ${#extra_args[@]} -gt 0 ]; then
        cmd+=("${extra_args[@]}")
    fi
    
    echo -e "${DIM}Command: ${WHITE}${cmd[*]}${NC}"
    echo ""
    
    local exit_code=0
    if "${cmd[@]}"; then
        exit_code=0
    else
        exit_code=$?
    fi
    echo ""
    if [ $exit_code -eq 0 ]; then
        print_success "Terrain generated successfully!"
        print_info "Output: $OUTPUT_DIR/terrain.vmf"
    else
        print_error "Generation failed with code $exit_code"
    fi
    
    return $exit_code
}

run_compile() {
    echo -e "${DIM}Compiling VMF to BSP${NC}"
    echo ""
    
    if ! check_project_python; then
        return 1
    fi
    
    # Select Proton
    if ! ensure_proton; then
        print_info "Compile requires Proton. Install via Steam."
        wait_enter
        return 1
    fi
    
    # Find VMF to compile
    local vmf_file="$LAST_VMF"
    
    if [ ! -f "$vmf_file" ]; then
        echo -ne "${YELLOW}No default VMF found. Enter path: ${NC}"
        read -r vmf_file
    else
        echo -e "Found last VMF: ${WHITE}$vmf_file${NC}"
        local use_default
        use_default=$(ask_yes_no "Use this file?" "Y")
        if [ "$use_default" != "yes" ]; then
            echo -ne "${CYAN}Enter VMF path: ${NC}"
            read -r vmf_file
        fi
    fi
    
    if [ ! -f "$vmf_file" ]; then
        print_error "VMF file not found: $vmf_file"
        wait_enter
        return 1
    fi
    
    echo ""
    echo -e "${GREEN}Compiling ${WHITE}$vmf_file${NC}${GREEN} with Proton...${NC}"
    echo ""
    
    # Set environment for Proton
    export PROTON_PATH
    export STEAM_COMPAT_DATA_PATH="${HOME}/.steam/steam"
    
    local exit_code=0
    if "$V2_SELECTED_PYTHON" tools/compile_vmf.py "$vmf_file"; then
        exit_code=0
    else
        exit_code=$?
    fi
    echo ""
    if [ $exit_code -eq 0 ]; then
        print_success "Compilation successful!"
    else
        print_error "Compilation failed with code $exit_code"
    fi
    
    return $exit_code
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
                run_v2_gui
                exit $?
                ;;
            --legacy-gui)
                run_legacy_gui
                exit $?
                ;;
            --cli)
                shift
                local preset=""
                if [ $# -gt 0 ] && [[ ! "$1" =~ ^-- ]]; then
                    preset="$1"
                    shift
                fi
                run_cli "$preset" "$@"
                exit $?
                ;;
            --compile)
                shift
                if [ $# -gt 0 ]; then
                    LAST_VMF="$1"
                fi
                run_compile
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
            --setup-legacy)
                setup_legacy
                exit $?
                ;;
            --smoke-v2)
                run_release_smoke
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
