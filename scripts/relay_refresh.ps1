param(
    [string]$Root = "",
    [string]$Program = "",
    [string]$RunDir = "",
    [string]$Label = "",
    [string[]]$Completed = @(),
    [string[]]$Doing = @(),
    [string[]]$Next = @(),
    [string[]]$Note = @(),
    [switch]$JsonBoot,
    [switch]$SkipBoot
)

$ErrorActionPreference = "Stop"

function Resolve-WorkspaceRoot {
    param([string]$ProvidedRoot)
    if ($ProvidedRoot -and $ProvidedRoot.Trim()) {
        return (Resolve-Path $ProvidedRoot).Path
    }
    return (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
}

function Get-PythonExe {
    param([string]$WorkspaceRoot)
    $venvPython = Join-Path $WorkspaceRoot ".venv\Scripts\python.exe"
    if (Test-Path $venvPython) {
        return $venvPython
    }
    $fallback = (Get-Command python -ErrorAction SilentlyContinue)
    if ($fallback) {
        return $fallback.Source
    }
    throw "No Python interpreter found. Expected $venvPython or a 'python' command on PATH."
}

function Invoke-RelayScript {
    param(
        [string]$PythonExe,
        [string]$WorkspaceRoot,
        [string]$ScriptName,
        [string[]]$Arguments
    )
    $scriptPath = Join-Path $WorkspaceRoot ("scripts\" + $ScriptName)
    if (-not (Test-Path $scriptPath)) {
        throw "Relay script not found: $scriptPath"
    }
    & $PythonExe $scriptPath @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Relay script failed: $ScriptName"
    }
}

$workspaceRoot = Resolve-WorkspaceRoot $Root
$pythonExe = Get-PythonExe $workspaceRoot

$commonArgs = @("--root", $workspaceRoot)
if ($Program -and $Program.Trim()) {
    $commonArgs += @("--program", $Program.Trim())
}

if (-not $SkipBoot) {
    $bootArgs = @()
    $bootArgs += $commonArgs
    if ($JsonBoot) {
        $bootArgs += "--json"
    }
    Invoke-RelayScript -PythonExe $pythonExe -WorkspaceRoot $workspaceRoot -ScriptName "relay_boot.py" -Arguments $bootArgs
}

$ranCheckpoint = $false
if ($RunDir -and $RunDir.Trim()) {
    $resolvedRunDir = $RunDir
    if (-not [System.IO.Path]::IsPathRooted($resolvedRunDir)) {
        $resolvedRunDir = Join-Path $workspaceRoot $resolvedRunDir
    }
    $resolvedRunDir = (Resolve-Path $resolvedRunDir).Path
    $resolvedLabel = if ($Label -and $Label.Trim()) { $Label.Trim() } else { Split-Path $resolvedRunDir -Leaf }

    $checkpointArgs = @()
    $checkpointArgs += $commonArgs
    $checkpointArgs += @("--run-dir", $resolvedRunDir, "--label", $resolvedLabel)
    Invoke-RelayScript -PythonExe $pythonExe -WorkspaceRoot $workspaceRoot -ScriptName "relay_checkpoint.py" -Arguments $checkpointArgs
    $ranCheckpoint = $true

    $Completed += ('Refreshed relay from run `{0}`' -f $resolvedLabel)
    $Note += ('Run source: `{0}`' -f $resolvedRunDir)
}

$shouldUpdateHandoff = $ranCheckpoint -or $Completed.Count -gt 0 -or $Doing.Count -gt 0 -or $Next.Count -gt 0 -or $Note.Count -gt 0
if ($shouldUpdateHandoff) {
    $handoffArgs = @()
    $handoffArgs += $commonArgs
    foreach ($item in $Completed) {
        if ($item -and $item.Trim()) {
            $handoffArgs += @("--completed", $item.Trim())
        }
    }
    foreach ($item in $Doing) {
        if ($item -and $item.Trim()) {
            $handoffArgs += @("--doing", $item.Trim())
        }
    }
    foreach ($item in $Next) {
        if ($item -and $item.Trim()) {
            $handoffArgs += @("--next", $item.Trim())
        }
    }
    foreach ($item in $Note) {
        if ($item -and $item.Trim()) {
            $handoffArgs += @("--note", $item.Trim())
        }
    }
    Invoke-RelayScript -PythonExe $pythonExe -WorkspaceRoot $workspaceRoot -ScriptName "relay_handoff.py" -Arguments $handoffArgs
}

Write-Host "relay_refresh complete." -ForegroundColor Green
