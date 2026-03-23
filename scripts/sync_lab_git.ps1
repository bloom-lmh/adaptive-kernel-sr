param(
    [string]$Branch = "",
    [string]$ServerHost = "192.168.31.43",
    [int]$Port = 22,
    [string]$User = "lmh",
    [string]$RemoteBareRepo = "/home/lmh/repos/adaptive-kernel-sr.git",
    [string]$RemoteStagingDir = "/home/lmh/upload_staging",
    [string]$HostKey = "ssh-ed25519 255 SHA256:T2N/dnhxa5D5E9SkYTG9r02eQ91ugRoRJ4DaPBICbHw",
    [string]$Password = ""
)

$ErrorActionPreference = "Stop"

function Invoke-Git {
    param(
        [Parameter(ValueFromRemainingArguments = $true)]
        [string[]]$Args
    )
    & git @Args
    if ($LASTEXITCODE -ne 0) {
        throw "git command failed: git $($Args -join ' ')"
    }
}

$repoRoot = (& git rev-parse --show-toplevel).Trim()
if (-not $repoRoot) {
    throw "Not inside a git repository."
}

Push-Location $repoRoot
try {
    if (-not $Branch) {
        $Branch = (& git rev-parse --abbrev-ref HEAD).Trim()
    }

    $status = & git status --porcelain
    if ($LASTEXITCODE -ne 0) {
        throw "Unable to read git status."
    }
    if ($status) {
        throw "Working tree has uncommitted changes. Commit or stash them before git sync."
    }

    $plink = Join-Path $env:TEMP "plink.exe"
    $pscp = Join-Path $env:TEMP "pscp.exe"
    if (-not (Test-Path $plink)) {
        throw "plink.exe not found in $env:TEMP"
    }
    if (-not (Test-Path $pscp)) {
        throw "pscp.exe not found in $env:TEMP"
    }

    $safeBranch = $Branch -replace "[^A-Za-z0-9._-]", "_"
    $bundleName = "adaptive-kernel-sr_$safeBranch.bundle"
    $bundlePath = Join-Path $env:TEMP $bundleName
    if (Test-Path $bundlePath) {
        Remove-Item $bundlePath -Force
    }

    Invoke-Git bundle create $bundlePath $Branch

    $sshArgs = @(
        "-ssh",
        "-batch",
        "-hostkey", $HostKey,
        "-P", "$Port",
        "-l", $User
    )
    $scpArgs = @(
        "-batch",
        "-hostkey", $HostKey,
        "-P", "$Port"
    )
    if ($Password) {
        $sshArgs += @("-pw", $Password)
        $scpArgs += @("-pw", $Password)
    }

    $remoteBareParent = ((Split-Path -Parent $RemoteBareRepo) -replace "\\", "/")
    & $plink @sshArgs $ServerHost "mkdir -p $RemoteStagingDir && mkdir -p $remoteBareParent"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to prepare remote directories."
    }

    & $pscp @scpArgs $bundlePath "${User}@${ServerHost}:${RemoteStagingDir}/$bundleName"
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to upload bundle to server."
    }

    $remoteCommand = @"
if [ ! -d "$RemoteBareRepo" ]; then
  git init --bare "$RemoteBareRepo" >/dev/null
fi
git --git-dir="$RemoteBareRepo" fetch "$RemoteStagingDir/$bundleName" "${Branch}:refs/heads/${Branch}" >/dev/null
git --git-dir="$RemoteBareRepo" symbolic-ref HEAD "refs/heads/${Branch}"
git --git-dir="$RemoteBareRepo" rev-parse --short "${Branch}"
"@
    $remoteCommit = & $plink @sshArgs $ServerHost $remoteCommand
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to import bundle on server."
    }

    Write-Host "Synced branch '$Branch' to ${User}@${ServerHost}:$RemoteBareRepo"
    Write-Host ("Remote commit: " + ($remoteCommit | Select-Object -Last 1).Trim())
    Write-Host "Next step on server (optional working copy update):"
    Write-Host "  git clone $RemoteBareRepo ~/adaptive-kernel-sr"
}
finally {
    Pop-Location
}
