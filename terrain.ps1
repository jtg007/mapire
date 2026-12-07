<#
.SYNOPSIS
    Mapire Windows launcher & local virtual environment manager (PowerShell counterpart to terrain.sh).

.EXAMPLE
    .\terrain.ps1                # Launch Mapire desktop GUI (auto-creates .venv if missing)
    .\terrain.ps1 -Setup         # Create .venv and install runtime dependencies
    .\terrain.ps1 -Doctor        # Print read-only Python & environment diagnostics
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
    [switch]$BuildExe,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$GuiArgs
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$VenvDir = Join-Path $RepoRoot ".venv"
$VenvPython = Join-Path $VenvDir "Scripts\python.exe"
$Requirements = Join-Path $RepoRoot "config\requirements.txt"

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

Push-Location $RepoRoot
try {
    if ($Doctor) {
        $py = if (Test-Path $VenvPython) { @($VenvPython) } else { Find-SystemPython }
        Write-Host "Repository: $RepoRoot"
        Write-Host "Venv exists: $(Test-Path $VenvPython)"
        Invoke-Py -PyCmd $py -Arguments @("--version")
        Invoke-Py -PyCmd $py -Arguments @("-m", "tools.release_info")
        Invoke-Py -PyCmd $py -Arguments @("-c", "import sys; from tools.v2_environment import collect_report; r = collect_report(); bad = [m['name'] + ':' + m['status'].upper() for m in r['imports'] if m['status'] != 'ok']; print('Python policy:', 'OK (>=' + r['minimum_python'] + ')' if r['python_compatible'] else 'INCOMPATIBLE (requires >=' + r['minimum_python'] + ')'); print('Runtime modules:', 'OK' if not bad else ', '.join(bad)); sys.exit(0 if r['healthy'] else 1)")
        exit 0
    }

    if ($Version) {
        $py = if (Test-Path $VenvPython) { @($VenvPython) } else { Find-SystemPython }
        Invoke-Py -PyCmd $py -Arguments @("-m", "tools.release_info")
        exit 0
    }

    if ($Setup) {
        Ensure-Venv -ForceReinstall
        Write-Host "Mapire Windows environment is ready. Run .\terrain.ps1 to launch."
        exit 0
    }

    if ($Repair) {
        Ensure-Venv -ForceReinstall
        exit 0
    }

    Ensure-Venv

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
