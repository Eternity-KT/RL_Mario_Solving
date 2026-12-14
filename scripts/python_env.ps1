function Resolve-ProjectPython {
    param(
        [Parameter(Mandatory = $true)][string]$RepoRoot,
        [string]$PythonExe,
        [switch]$UseRepoVenv
    )

    if ($PythonExe) {
        if (-not (Test-Path -LiteralPath $PythonExe -PathType Leaf)) {
            throw "Python executable not found: $PythonExe"
        }
        $candidate = $PythonExe
    } elseif (-not $UseRepoVenv -and $env:VIRTUAL_ENV) {
        $candidate = Join-Path $env:VIRTUAL_ENV "Scripts\python.exe"
    } elseif (-not $UseRepoVenv -and $env:CONDA_PREFIX -and $env:CONDA_DEFAULT_ENV -ne "base") {
        $candidate = Join-Path $env:CONDA_PREFIX "python.exe"
    } else {
        $candidate = Join-Path $RepoRoot ".venv\Scripts\python.exe"
    }

    if (-not (Test-Path -LiteralPath $candidate -PathType Leaf)) {
        throw "Python executable not found: $candidate. Activate mario-ppo, run scripts/setup.ps1, or pass -PythonExe."
    }
    $path = (Resolve-Path -LiteralPath $candidate).Path
    & $path -c "import sys; sys.exit(0 if (3, 10) <= sys.version_info[:2] <= (3, 12) else 1)"
    if ($LASTEXITCODE -ne 0) {
        throw "Unsupported Python at $path. Use Python 3.10-3.12 (3.11 recommended), or pass -PythonExe."
    }
    return $path
}
