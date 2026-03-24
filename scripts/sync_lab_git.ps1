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
    $usePutty = (Test-Path $plink) -and (Test-Path $pscp)
    $python = Join-Path $repoRoot ".venv\Scripts\python.exe"
    if (-not (Test-Path $python)) {
        $python = "python"
    }

    $safeBranch = $Branch -replace "[^A-Za-z0-9._-]", "_"
    $bundleName = "adaptive-kernel-sr_$safeBranch.bundle"
    $bundlePath = Join-Path $env:TEMP $bundleName
    if (Test-Path $bundlePath) {
        Remove-Item $bundlePath -Force
    }

    Invoke-Git bundle create $bundlePath $Branch

    if ($usePutty) {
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
    }
    else {
        $syncScriptPath = Join-Path $env:TEMP "sync_lab_git_paramiko.py"
        $syncScript = @'
import argparse
import posixpath
import paramiko

parser = argparse.ArgumentParser()
parser.add_argument("--host", required=True)
parser.add_argument("--port", type=int, required=True)
parser.add_argument("--user", required=True)
parser.add_argument("--password", default="")
parser.add_argument("--bundle", required=True)
parser.add_argument("--bundle-name", required=True)
parser.add_argument("--remote-bare-repo", required=True)
parser.add_argument("--remote-staging-dir", required=True)
parser.add_argument("--branch", required=True)
args = parser.parse_args()

client = paramiko.SSHClient()
client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
connect_kwargs = {
    "hostname": args.host,
    "port": args.port,
    "username": args.user,
    "timeout": 20,
    "banner_timeout": 20,
    "auth_timeout": 20,
}
if args.password:
    connect_kwargs["password"] = args.password
client.connect(**connect_kwargs)

remote_bare_parent = posixpath.dirname(args.remote_bare_repo.rstrip("/"))
remote_bundle = posixpath.join(args.remote_staging_dir.rstrip("/"), args.bundle_name)
stdin, stdout, stderr = client.exec_command(
    f"mkdir -p {args.remote_staging_dir} && mkdir -p {remote_bare_parent}"
)
status = stdout.channel.recv_exit_status()
if status != 0:
    raise RuntimeError(stderr.read().decode("utf-8", errors="replace"))

sftp = client.open_sftp()
sftp.put(args.bundle, remote_bundle)
sftp.close()

remote_command = f"""
if [ ! -d "{args.remote_bare_repo}" ]; then
  git init --bare "{args.remote_bare_repo}" >/dev/null
fi
git --git-dir="{args.remote_bare_repo}" fetch "{remote_bundle}" "{args.branch}:refs/heads/{args.branch}" >/dev/null
git --git-dir="{args.remote_bare_repo}" symbolic-ref HEAD "refs/heads/{args.branch}"
git --git-dir="{args.remote_bare_repo}" rev-parse --short "{args.branch}"
"""
stdin, stdout, stderr = client.exec_command(remote_command)
status = stdout.channel.recv_exit_status()
output = stdout.read().decode("utf-8", errors="replace").strip()
error = stderr.read().decode("utf-8", errors="replace").strip()
client.close()
if status != 0:
    raise RuntimeError(error)
print(output.splitlines()[-1] if output else "")
'@
        Set-Content -Path $syncScriptPath -Value $syncScript -Encoding UTF8

        $remoteCommit = & $python $syncScriptPath `
            --host $ServerHost `
            --port $Port `
            --user $User `
            --password $Password `
            --bundle $bundlePath `
            --bundle-name $bundleName `
            --remote-bare-repo $RemoteBareRepo `
            --remote-staging-dir $RemoteStagingDir `
            --branch $Branch
        if ($LASTEXITCODE -ne 0) {
            throw "Failed to import bundle on server via Paramiko."
        }
    }

    Write-Host "Synced branch '$Branch' to ${User}@${ServerHost}:$RemoteBareRepo"
    Write-Host ("Remote commit: " + ($remoteCommit | Select-Object -Last 1).Trim())
    Write-Host "Next step on server (optional working copy update):"
    Write-Host "  git clone $RemoteBareRepo ~/adaptive-kernel-sr"
}
finally {
    Pop-Location
}
