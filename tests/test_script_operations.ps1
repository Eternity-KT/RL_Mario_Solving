# Run from Windows PowerShell. A stub interpreter captures calls without starting training.
$ErrorActionPreference = "Stop"
$source = Split-Path -Parent $PSScriptRoot
$tempRoot = [IO.Path]::GetFullPath([IO.Path]::GetTempPath())
$case = Join-Path $tempRoot ("mario-ops-" + [guid]::NewGuid().ToString("N"))
$scripts = Join-Path $case "scripts"
New-Item -ItemType Directory -Path $scripts | Out-Null
foreach ($file in "python_env.ps1", "setup.ps1", "train.ps1", "smoke_test.ps1") {
    Copy-Item -LiteralPath (Join-Path $source "scripts/$file") -Destination $scripts
}

$stub = Join-Path $case "python.cmd"
$env:MARIO_SCRIPT_CALLS = Join-Path $case "calls.txt"
@'
@echo off
if "%~1"=="-c" exit /b 0
echo %*>>"%MARIO_SCRIPT_CALLS%"
if "%1 %2"=="-m pytest" exit /b 7
exit /b 0
'@ | Set-Content -LiteralPath $stub

. (Join-Path $scripts "python_env.ps1")
if ((Resolve-ProjectPython -RepoRoot $case -PythonExe $stub) -ne $stub) {
    throw "Explicit interpreter was ignored"
}

# Probe interpreter precedence with fake paths and run the version check via the stub.
& {
    $repoPython = Join-Path $case ".venv/Scripts/python.exe"
    $condaPython = Join-Path $case "conda/python.exe"
    $activePython = Join-Path $case "active/Scripts/python.exe"
    foreach ($file in $repoPython, $condaPython, $activePython) {
        New-Item -ItemType Directory -Path (Split-Path -Parent $file) | Out-Null
        New-Item -ItemType File -Path $file | Out-Null
    }
    function Resolve-Path {
        param([string]$LiteralPath)
        $probe.Path = [IO.Path]::GetFullPath($LiteralPath)
        [pscustomobject]@{ Path = $stub }
    }
    $probe = @{ Path = "" }
    $previous = @($env:VIRTUAL_ENV, $env:CONDA_PREFIX, $env:CONDA_DEFAULT_ENV)
    try {
        $env:VIRTUAL_ENV = ""
        $env:CONDA_PREFIX = Join-Path $case "conda"
        $env:CONDA_DEFAULT_ENV = "base"
        Resolve-ProjectPython -RepoRoot $case | Out-Null
        if ($probe.Path -ne [IO.Path]::GetFullPath($repoPython)) { throw "Conda base masked repo .venv" }

        $env:CONDA_DEFAULT_ENV = "mario-ppo"
        Resolve-ProjectPython -RepoRoot $case | Out-Null
        if ($probe.Path -ne [IO.Path]::GetFullPath($condaPython)) { throw "Named Conda was ignored" }

        $env:VIRTUAL_ENV = Join-Path $case "active"
        Resolve-ProjectPython -RepoRoot $case | Out-Null
        if ($probe.Path -ne [IO.Path]::GetFullPath($activePython)) { throw "Active virtualenv was ignored" }
    } finally {
        $env:VIRTUAL_ENV, $env:CONDA_PREFIX, $env:CONDA_DEFAULT_ENV = $previous
    }
}

$oldRun = Join-Path $case "runs/1-1/smoke_test"
New-Item -ItemType Directory -Path $oldRun | Out-Null
$resolvedRun = (Resolve-Path -LiteralPath $oldRun).Path
if (-not $resolvedRun.StartsWith("$case\", [StringComparison]::OrdinalIgnoreCase)) {
    throw "Smoke fixture resolved outside its temporary directory"
}
$marker = Join-Path $oldRun "keep.txt"
Set-Content -LiteralPath $marker "keep"

$failures = @()
$smoke = Join-Path $scripts "smoke_test.ps1"
& powershell.exe -NoProfile -ExecutionPolicy Bypass -File $smoke -SkipTests -Steps 64 -NumEnvs 1 -PythonExe $stub
if ($LASTEXITCODE -ne 0) { $failures += "Smoke launch failed" }
if (-not (Test-Path -LiteralPath $marker)) { $failures += "Smoke deleted a prior run" }
$calls = Get-Content -LiteralPath $env:MARIO_SCRIPT_CALLS
if (-not ($calls -match '-m mario_ppo.train.*run_dir=runs/1-1/smoke_test_[0-9a-f]+')) {
    $failures += "Smoke did not pass a unique run_dir"
}

& powershell.exe -NoProfile -ExecutionPolicy Bypass -File (Join-Path $scripts "setup.ps1") -PythonExe $stub
if ($LASTEXITCODE -eq 0) { $failures += "Setup reported success after pytest failed" }
if ($failures.Count) { throw ($failures -join [Environment]::NewLine) }
Write-Output "PowerShell operation checks passed. Temporary fixture: $case"
