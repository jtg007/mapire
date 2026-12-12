<#
.SYNOPSIS
    Mapire Windows launcher & local virtual environment manager (PowerShell counterpart to terrain.sh).

.EXAMPLE
    .\terrain.ps1                # Launch Mapire desktop GUI (auto-creates .venv if missing)
    .\terrain.ps1 -Setup         # Create .venv and install runtime dependencies
    .\terrain.ps1 -Doctor        # Print read-only Python & environment diagnostics
    .\terrain.ps1 -BuildNative   # Build & install native Rust extension (mapire_native) in .venv
    .\terrain.ps1 -Smoke         # Run bounded offline release smoke check
    .\terrain.ps1 -Compile map.vmf --help # Compile VMF or project via source.compiler
    .\terrain.ps1 -Version       # Print Mapire version metadata
#>
[CmdletBinding()]
param(
    [switch]$Setup,
    [switch]$Repair,
    [switch]$Doctor,
    [switch]$Version,
    [switch]$Smoke,
    [switch]$Compile,
    [switch]$BuildNative,
    [switch]$BuildExe,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$GuiArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$Requirements = Join-Path $RepoRoot "config\requirements.txt"
$NativeManifest = Join-Path $RepoRoot "native\mapire_native\Cargo.toml"

function Find-SystemPython {
    if ($env:TERRAIN_PYTHON -and (Test-Path $env:TERRAIN_PYTHON)) {
        return @($env:TERRAIN_PYTHON)
    }
    foreach ($candidate in @("py", "python", "python3")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd) {
            if ($candidate -eq "py") {
                return @($cmd.Source, "-3")
            }
            return @($cmd.Source)
        }
    }
    throw "Python 3.11+ was not found on PATH. Install Python from https://www.python.org/downloads/windows/ or download the standalone Mapire Windows build from GitHub Releases."
}

function Invoke-Py {
    param([string[]]$PyCmd, [string[]]$Arguments)
    $exe = $PyCmd[0]
    $prefix = @()
    if ($PyCmd.Length -gt 1) {
        $prefix = $PyCmd[1..($PyCmd.Length - 1)]
    }
    & $exe @prefix @Arguments
    if ($LASTEXITCODE -ne 0) {
        exit $LASTEXITCODE
    }
}

function Ensure-Venv {
    param([switch]$ForceReinstall)
    if (-not (Test-Path $VenvPython)) {
        $sysPy = Find-SystemPython
        Write-Host "Creating project-local virtual environment in .venv..."
        Invoke-Py -PyCmd $sysPy -Arguments @("-m", "venv", $VenvDir)
        $ForceReinstall = $true
    }
    if ($ForceReinstall) {
        Write-Host "Installing Mapire runtime dependencies from config\requirements.txt..."
        & $VenvPython -m pip install --upgrade pip
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPython -m pip install -r $Requirements
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
}

function Build-NativeExtension {
    param([switch]$Optional)
    if (-not (Test-Path $NativeManifest)) {
        if ($Optional) { return }
        throw "Native Rust crate manifest not found: $NativeManifest"
    }
    $cargoCmd = Get-Command cargo -ErrorAction SilentlyContinue
    $rustcCmd = Get-Command rustc -ErrorAction SilentlyContinue
    if (-not $cargoCmd -or -not $rustcCmd) {
        if ($Optional) {
            Write-Host "Rust toolchain (cargo/rustc) not detected; skipping optional mapire_native build (Python fallback active)."
            return
        }
        throw "Rust toolchain (cargo and rustc) is required to build mapire_native natively. Install from https://rustup.rs/ (no Docker required) and retry .\terrain.ps1 -BuildNative."
    }

    $venvMaturin = Join-Path $VenvDir "Scripts\maturin.exe"
    $maturinExe = $null
    $maturinPrefix = @()
    if (Test-Path $venvMaturin) {
        $maturinExe = $venvMaturin
    } elseif ($sysMaturin = Get-Command maturin -ErrorAction SilentlyContinue) {
        $maturinExe = $sysMaturin.Source
    } elseif ($uvCmd = Get-Command uv -ErrorAction SilentlyContinue) {
        $maturinExe = $uvCmd.Source
        $maturinPrefix = @("tool", "run", "maturin")
    } else {
        Write-Host "Installing maturin into .venv for native Rust build..."
        & $VenvPython -m pip install --disable-pip-version-check "maturin>=1.7,<2.0"
        if ($LASTEXITCODE -ne 0) {
            if ($Optional) {
                Write-Warning "Could not install maturin; continuing with Python fallback."
                return
            }
            exit $LASTEXITCODE
        }
        $maturinExe = $venvMaturin
    }

    $wheelDir = Join-Path ([System.IO.Path]::GetTempPath()) ("mapire-native-wheel-" + [System.Guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Path $wheelDir -Force | Out-Null
    try {
        Write-Host "Building native Rust extension mapire_native (release profile, no Docker)..."
        & $maturinExe @maturinPrefix build --release -m $NativeManifest -i $VenvPython --out $wheelDir
        if ($LASTEXITCODE -ne 0) {
            if ($Optional) {
                Write-Warning "Optional mapire_native build failed; continuing with Python fallback."
                return
            }
            exit $LASTEXITCODE
        }
        & $VenvPython -m pip install --disable-pip-version-check --force-reinstall --no-deps --find-links $wheelDir --no-index mapire-native
        if ($LASTEXITCODE -ne 0) {
            if ($Optional) {
                Write-Warning "Failed to install built mapire_native wheel; continuing with Python fallback."
                return
            }
            exit $LASTEXITCODE
        }
        & $VenvPython -c "from core.native_backend import require_native_backend; m = require_native_backend(); print(f'mapire_native ready: v{m.__version__} (abi v{m.ABI_VERSION}, profile={m.BUILD_PROFILE})')"
        if ($LASTEXITCODE -ne 0) {
            if ($Optional) {
                Write-Warning "mapire_native verification failed; continuing with Python fallback."
                return
            }
            exit $LASTEXITCODE
        }
    }
    finally {
        Remove-Item -Recurse -Force $wheelDir -ErrorAction SilentlyContinue
    }
}

Push-Location $RepoRoot
try {
    if ($Doctor) {
        $py = if (Test-Path $VenvPython) { @($VenvPython) } else { Find-SystemPython }
        Write-Host "Repository: $RepoRoot"
        Write-Host "Venv exists: $(Test-Path $VenvPython)"
        $hasCargo = [bool](Get-Command cargo -ErrorAction SilentlyContinue)
        Write-Host "Rust toolchain (cargo): $(if ($hasCargo) { 'detected' } else { 'not detected' })"
        Invoke-Py -PyCmd $py -Arguments @("--version")
        Invoke-Py -PyCmd $py -Arguments @("-m", "tools.release_info")
        Invoke-Py -PyCmd $py -Arguments @("-c", "import sys; from tools.v2_environment import collect_report; r = collect_report(); bad = [m['name'] + ':' + m['status'].upper() for m in r['imports'] if m['status'] != 'ok']; nat = r.get('native') or {}; nat_str = f\"{nat.get('status', 'missing').upper()} (active={nat.get('active_backend', 'python')}, version={nat.get('version') or '-'}, abi={nat.get('abi_version') or '-'})\"; print('Python policy:', 'OK (>=' + r['minimum_python'] + ')' if r['python_compatible'] else 'INCOMPATIBLE (requires >=' + r['minimum_python'] + ')'); print('Runtime modules:', 'OK' if not bad else ', '.join(bad)); print('Native backend:', nat_str); sys.exit(0 if r['healthy'] else 1)")
        exit 0
    }

    if ($Version) {
        $py = if (Test-Path $VenvPython) { @($VenvPython) } else { Find-SystemPython }
        Invoke-Py -PyCmd $py -Arguments @("-m", "tools.release_info")
        exit 0
    }

    if ($Setup) {
        Ensure-Venv -ForceReinstall
        if ($env:MAPIRE_SKIP_NATIVE_BUILD -ne "1") {
            Build-NativeExtension -Optional
        }
        Write-Host "Mapire Windows environment is ready. Run .\terrain.ps1 to launch."
        exit 0
    }

    if ($Repair) {
        Ensure-Venv -ForceReinstall
        if ($env:MAPIRE_SKIP_NATIVE_BUILD -ne "1") {
            Build-NativeExtension -Optional
        }
        exit 0
    }

    Ensure-Venv

    if ($BuildNative) {
        Build-NativeExtension
        exit 0
    }

    if ($Smoke) {
        $env:QT_QPA_PLATFORM = "offscreen"
        & $VenvPython -m tools.release_smoke
        exit $LASTEXITCODE
    }

    if ($Compile) {
        & $VenvPython -B -m source.compiler @GuiArgs
        exit $LASTEXITCODE
    }

    if ($BuildExe) {
        & $VenvPython -c "from core.native_backend import require_native_backend; require_native_backend()" 2>$null
        if ($LASTEXITCODE -ne 0) {
            Build-NativeExtension
        }
        & $VenvPython -m pip install pyinstaller
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $VenvPython build_exe.py --onedir --zip
        exit $LASTEXITCODE
    }

    & $VenvPython -m ui @GuiArgs
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}
