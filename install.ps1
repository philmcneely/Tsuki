<#
.SYNOPSIS
    One-command installer & SmallTide integrator for Tsuki (Pure-Rust Continual RL & Self-Distillation).

.DESCRIPTION
    1. Detects your NVIDIA GPU architecture (`sm_XX`) and builds `tsuki.exe` (zero Python/PyTorch).
       Tsuki builds its own copy of the SmallTide engine at the commit pinned in Cargo.toml, so your
       SmallTide (git or zip, older or newer) is never rebuilt and its version does not matter for the build.
    2. Initializes Tsuki's local store (`overlays/`, `skills/`, `reports/`, `data/waking_logs/`).
    3. Wires `SMALLTIDE_OVERLAY` into your SmallTide `.env` preset(s) (with `.bak` backup) so SmallTide
       automatically loads your latest promoted dream overlay with 0% serving slowdown.
    4. Writes Tsuki's settings file `tsuki.env` (proxy address, model server, nightly dream time).
       The waking-log proxy starts the nightly dream; no Windows scheduled task is registered.

.EXAMPLE
    .\install.ps1
.EXAMPLE
    .\install.ps1 -SmallTideDir C:\Users\you\git\smalltide -ModelDir C:\Users\you\git\smalltide\models\Qwen4-35B-A3B-NVFP4 -DreamTime 00:00
.EXAMPLE
    .\install.ps1 -SkipBuild -NoSchedule
#>
[CmdletBinding()]
param(
    [string]$SmallTideDir = "",
    [string]$ModelDir = "",
    [string]$ModelName = "qwen4-35b-a3b",
    [string]$BaseUrl = "http://127.0.0.1:8001",
    [string]$DreamTime = "00:00",
    [int]$IdleMins = 20,
    [string]$EnvFile = "",
    [switch]$SkipBuild,
    [switch]$SkipSmallTideRebuild,  # kept for older scripts; smalltide-cli is no longer rebuilt by default
    [switch]$RebuildSmallTide,      # opt in: also rebuild your own smalltide-cli from your SmallTide checkout
    [switch]$NoEnvPatch,
    [switch]$NoSchedule
)

$ErrorActionPreference = "Stop"
$TsukiRoot = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Cyan
Write-Host "  Tsuki Installer — Pure-Rust O(1)-VRAM Continual RL for SmallTide" -ForegroundColor Cyan
Write-Host "========================================================================" -ForegroundColor Cyan

# 1. Locate SmallTide directory
if (-not $SmallTideDir) {
    $candidates = @(
        (Join-Path (Split-Path -Parent $TsukiRoot) "smalltide"),
        (Join-Path $HOME "git\smalltide"),
        (Join-Path $TsukiRoot "..\smalltide")
    )
    foreach ($c in $candidates) {
        if (Test-Path (Join-Path $c "Cargo.toml")) {
            $SmallTideDir = (Resolve-Path $c).Path
            break
        }
    }
}
if (-not $SmallTideDir -or -not (Test-Path (Join-Path $SmallTideDir "Cargo.toml"))) {
    Write-Host "[ERROR] Could not locate SmallTide repository. Pass -SmallTideDir <PATH>." -ForegroundColor Red
    exit 1
}
Write-Host "[1/5] SmallTide repo : $SmallTideDir"

# Auto-detect model directory
if (-not $ModelDir) {
    $q4 = Join-Path $SmallTideDir "models\Qwen4-35B-A3B-NVFP4"
    $ink = Join-Path $SmallTideDir "models\Inkling-2-Mini-Unbound-noloop-v2-cand"
    if (Test-Path $q4) {
        $ModelDir = $q4
        if (-not $PSBoundParameters.ContainsKey("ModelName")) { $ModelName = "qwen4-35b-a3b" }
    } elseif (Test-Path $ink) {
        $ModelDir = $ink
        if (-not $PSBoundParameters.ContainsKey("ModelName")) { $ModelName = "inkling-2-mini" }
    } else {
        $ModelDir = $q4
    }
}
Write-Host "      Target model   : $ModelName ($ModelDir)"

# Detect CUDA SM architecture from nvidia-smi
if (-not $env:SMALLTIDE_CUDA_ARCH) {
    try {
        $cc = (& nvidia-smi --query-gpu=compute_cap --format=csv,noheader | Select-Object -First 1).Trim()
        if ($cc -match '^(\d+)\.(\d+)$') {
            $env:SMALLTIDE_CUDA_ARCH = "sm_$($Matches[1])$($Matches[2])"
        }
    } catch {}
}
if (-not $env:SMALLTIDE_CUDA_ARCH) { $env:SMALLTIDE_CUDA_ARCH = "sm_89" }
Write-Host "      CUDA arch      : $env:SMALLTIDE_CUDA_ARCH"

# 2. Build Tsuki (Pure Rust + CUDA)
$TsukiExe = Join-Path $TsukiRoot "target\release\tsuki.exe"
if (-not $SkipBuild) {
    Write-Host "[2/5] Building tsuki.exe (release; the first build fetches the pinned SmallTide engine source)..." -ForegroundColor Yellow
    & cargo build --release --manifest-path (Join-Path $TsukiRoot "Cargo.toml")
    if ($LASTEXITCODE -ne 0) {
        Write-Host "[ERROR] cargo build failed." -ForegroundColor Red
        exit $LASTEXITCODE
    }
    Write-Host "      Built -> $TsukiExe" -ForegroundColor Green
} else {
    Write-Host "[2/5] Skipping build (-SkipBuild): $TsukiExe"
}

# Opt-in (-RebuildSmallTide): rebuild your own smalltide-cli if it is not running. Not needed for Tsuki.
if (-not $SkipBuild -and $RebuildSmallTide -and -not $SkipSmallTideRebuild) {
    $runningCli = Get-Process -Name "smalltide-cli" -ErrorAction SilentlyContinue
    if ($runningCli) {
        Write-Host "      Note: smalltide-cli is currently running (PID $($runningCli.Id -join ','))." -ForegroundColor DarkYellow
        Write-Host "      Skipping live rebuild of smalltide-cli.exe; rebuild it once after stopping your server:" -ForegroundColor DarkYellow
        Write-Host "        cargo build --release --manifest-path `"$SmallTideDir\Cargo.toml`" -p smalltide-cli" -ForegroundColor DarkYellow
    } else {
        Write-Host "      Updating smalltide-cli.exe with SMALLTIDE_OVERLAY & --overlay support..." -ForegroundColor Yellow
        & cargo build --release --manifest-path (Join-Path $SmallTideDir "Cargo.toml") -p smalltide-cli
        if ($LASTEXITCODE -ne 0) {
            Write-Host "      Warning: smalltide-cli rebuild failed (you can rebuild it manually later)." -ForegroundColor DarkYellow
        }
    }
}

# 3. Initialize directories
Write-Host "[3/5] Initializing Tsuki store directories..."
foreach ($d in @("overlays\current", "skills", "reports", "tasks", "data\waking_logs")) {
    New-Item -ItemType Directory -Force -Path (Join-Path $TsukiRoot $d) | Out-Null
}
$ActiveOverlayPath = Join-Path $TsukiRoot "overlays\current\overlay.safetensors"

# 4. Wire SMALLTIDE_OVERLAY into SmallTide .env preset(s)
if (-not $NoEnvPatch) {
    Write-Host "[4/5] Wiring SMALLTIDE_OVERLAY into SmallTide .env config..."
    $targetEnvs = @()
    if ($EnvFile) {
        $resolved = if (Test-Path $EnvFile) { (Resolve-Path $EnvFile).Path } else { Join-Path $SmallTideDir $EnvFile }
        if (Test-Path $resolved) { $targetEnvs += $resolved }
    } else {
        $targetEnvs = Get-ChildItem -Path $SmallTideDir -Filter ".env.qwen4*" -File -ErrorAction SilentlyContinue | ForEach-Object { $_.FullName }
        if ($targetEnvs.Count -eq 0 -and (Test-Path (Join-Path $SmallTideDir ".env"))) {
            $targetEnvs += (Join-Path $SmallTideDir ".env")
        }
    }

    if ($targetEnvs.Count -eq 0) {
        Write-Host "      No SmallTide .env.qwen4* file found. Add this line to your SmallTide .env manually:" -ForegroundColor DarkYellow
        Write-Host "        SMALLTIDE_OVERLAY=$ActiveOverlayPath"
    } else {
        foreach ($ef in $targetEnvs) {
            $lines = Get-Content -Path $ef
            $hasKey = $lines | Where-Object { $_ -match '^\s*SMALLTIDE_OVERLAY\s*=' }
            if ($hasKey) {
                Write-Host "      Already configured: $(Split-Path -Leaf $ef)" -ForegroundColor DarkGray
            } else {
                Copy-Item -Path $ef -Destination "$ef.bak" -Force
                Add-Content -Path $ef -Value "`n# Tsuki continual RL overlay (auto-skipped if not yet dreamed; 0% runtime overhead)`nSMALLTIDE_OVERLAY=$ActiveOverlayPath"
                Write-Host "      Updated $(Split-Path -Leaf $ef) (backup: $(Split-Path -Leaf $ef).bak)" -ForegroundColor Green
            }
        }
    }
} else {
    Write-Host "[4/5] Skipping SmallTide .env wiring (-NoEnvPatch)."
}

# 5. Tsuki's own settings file (tsuki.env). The waking-log proxy reads it and starts the nightly dream.
function Set-TsukiEnvLine([string]$Path, [string]$Key, [string]$Value) {
    $lines = [System.Collections.Generic.List[string]]::new()
    foreach ($l in [System.IO.File]::ReadAllLines($Path)) { $lines.Add($l) }
    $pattern = '^\s*#?\s*' + [regex]::Escape($Key) + '='
    $done = $false
    for ($i = 0; $i -lt $lines.Count; $i++) {
        if (-not $done -and $lines[$i] -match $pattern) { $lines[$i] = "$Key=$Value"; $done = $true }
    }
    if (-not $done) { $lines.Add("$Key=$Value") }
    [System.IO.File]::WriteAllLines($Path, $lines, (New-Object System.Text.UTF8Encoding($false)))
}
$TsukiEnv = Join-Path $TsukiRoot "tsuki.env"
$DreamAt = if ($NoSchedule) { "off" } else { $DreamTime }
if (-not (Test-Path $TsukiEnv)) {
    Write-Host "[5/5] Writing Tsuki settings: tsuki.env (nightly dream at $DreamAt, idle >= ${IdleMins}m)..."
    Copy-Item -Path (Join-Path $TsukiRoot "tsuki.env.example") -Destination $TsukiEnv
    Set-TsukiEnvLine $TsukiEnv "TSUKI_SERVER" $BaseUrl
    Set-TsukiEnvLine $TsukiEnv "TSUKI_DREAM_AT" $DreamAt
    Set-TsukiEnvLine $TsukiEnv "TSUKI_IDLE_MINS" "$IdleMins"
    Set-TsukiEnvLine $TsukiEnv "TSUKI_MODEL" $ModelName
    Set-TsukiEnvLine $TsukiEnv "TSUKI_MODEL_DIR" $ModelDir
} else {
    # Keep the user's file; change only what was asked for on this command line.
    Write-Host "[5/5] Keeping existing Tsuki settings: tsuki.env"
    if ($PSBoundParameters.ContainsKey('BaseUrl'))   { Set-TsukiEnvLine $TsukiEnv "TSUKI_SERVER" $BaseUrl }
    if ($PSBoundParameters.ContainsKey('DreamTime') -or $NoSchedule) { Set-TsukiEnvLine $TsukiEnv "TSUKI_DREAM_AT" $DreamAt }
    if ($PSBoundParameters.ContainsKey('IdleMins'))  { Set-TsukiEnvLine $TsukiEnv "TSUKI_IDLE_MINS" "$IdleMins" }
    if ($PSBoundParameters.ContainsKey('ModelName')) { Set-TsukiEnvLine $TsukiEnv "TSUKI_MODEL" $ModelName }
    if ($PSBoundParameters.ContainsKey('ModelDir'))  { Set-TsukiEnvLine $TsukiEnv "TSUKI_MODEL_DIR" $ModelDir }
}

Write-Host ""
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  Tsuki installation complete!" -ForegroundColor Green
Write-Host "========================================================================" -ForegroundColor Green
Write-Host "  Active Overlay : $ActiveOverlayPath"
Write-Host "  Settings       : $TsukiEnv"
Write-Host "  Nightly Dream  : $DreamAt, started by the proxy once no request has arrived for ${IdleMins}m (keep tsuki-proxy.cmd running)"
Write-Host ""
Write-Host "  Quick Commands:"
Write-Host "    Status       : `"$TsukiExe`" status"
Write-Host "    Dream Now    : `"$TsukiExe`" sleep --opsd --auto-promote --consolidate-skills"
Write-Host "    Rollback     : `"$TsukiExe`" rollback"
Write-Host "    Proxy        : .\tsuki-proxy.cmd   (logs the day, starts the nightly dream)"
Write-Host ""
