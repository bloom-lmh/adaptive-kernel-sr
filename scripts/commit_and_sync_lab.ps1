param(
    [string]$Message = "",
    [switch]$SkipSync,
    [string]$Password = "",
    [string]$Branch = ""
)

$ErrorActionPreference = "Stop"

$repoRoot = (& git rev-parse --show-toplevel).Trim()
if (-not $repoRoot) {
    throw "Not inside a git repository."
}

Push-Location $repoRoot
try {
    if (-not $Branch) {
        $Branch = (& git rev-parse --abbrev-ref HEAD).Trim()
    }

    & git add -A
    if ($LASTEXITCODE -ne 0) {
        throw "git add failed."
    }

    $hasChanges = & git diff --cached --quiet
    if ($LASTEXITCODE -eq 0) {
        Write-Host "No staged changes to commit."
        return
    }

    if (-not $Message) {
        $timestamp = Get-Date -Format "yyyy-MM-dd HH:mm:ss"
        $Message = "Iter update: $timestamp"
    }

    & git commit -m $Message
    if ($LASTEXITCODE -ne 0) {
        throw "git commit failed."
    }

    $commit = (& git rev-parse --short HEAD).Trim()
    Write-Host "Committed: $commit"

    if (-not $SkipSync) {
        $syncScript = Join-Path $repoRoot "scripts\sync_lab_git.ps1"
        $syncArgs = @(
            "-NoProfile",
            "-ExecutionPolicy", "Bypass",
            "-File", $syncScript,
            "-Branch", $Branch
        )
        if ($Password) {
            $syncArgs += @("-Password", $Password)
        }
        & powershell @syncArgs
        if ($LASTEXITCODE -ne 0) {
            throw "Sync to lab server failed after commit."
        }
    }
}
finally {
    Pop-Location
}
