<#
.SYNOPSIS
    Build and package a self-contained Windows release zip for Tsuki (no Rust/CUDA toolchain needed for end users).

.DESCRIPTION
    Builds `target\release\tsuki.exe` (unless `-SkipBuild` is passed) and packages the runtime binary,
    installer, proxy, tasks, canaries, and starter kit into `dist\tsuki-<version>-windows-x64.zip`
    plus a `.sha256` checksum file. Private local state (`data/`, `overlays/`, `reports/`, `skills/`,
    `tsuki.env`, `tasks/distilled_waking.jsonl`, `__pycache__/`) is never included.

    When `-CudaArch` is omitted, `SMALLTIDE_CUDA_ARCH` is cleared for the build so SmallTide compiles
    its default multi-architecture CUDA kernels (when supported by your CUDA toolkit). Pass
    `-CudaArch sm_120` (or `sm_89`, etc.) to build for a single GPU architecture instead.

.EXAMPLE
    .\scripts\package-zip.ps1
.EXAMPLE
    .\scripts\package-zip.ps1 -Version 0.1.1 -CudaArch sm_120
.EXAMPLE
    .\scripts\package-zip.ps1 -SkipBuild
#>
[CmdletBinding()]
param(
    [string]$Version = "",
    [string]$CudaArch = "",
    [string]$OutDir = "",
    [switch]$SkipBuild
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path

if (-not $Version) {
    $cargoToml = Get-Content -Path (Join-Path $RepoRoot "Cargo.toml") -Raw
    if ($cargoToml -match '(?m)^version\s*=\s*"([^"]+)"') {
        $Version = $Matches[1]
    } else {
        $Version = "0.1.0"
    }
}

if (-not $OutDir) {
    $OutDir = Join-Path $RepoRoot "dist"
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$BuiltExe = Join-Path $RepoRoot "target\release\tsuki.exe"
if (-not $SkipBuild) {
    $prevArch = $env:SMALLTIDE_CUDA_ARCH
    try {
        if ($CudaArch) {
            $env:SMALLTIDE_CUDA_ARCH = $CudaArch
            Write-Host "[package] Building tsuki.exe (release, SMALLTIDE_CUDA_ARCH=$CudaArch)..." -ForegroundColor Yellow
        } else {
            Remove-Item Env:SMALLTIDE_CUDA_ARCH -ErrorAction SilentlyContinue
            Write-Host "[package] Building tsuki.exe (release, default CUDA arches)..." -ForegroundColor Yellow
        }
        & cargo build --release --manifest-path (Join-Path $RepoRoot "Cargo.toml")
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build failed with exit code $LASTEXITCODE"
        }
    } finally {
        if ($null -ne $prevArch -and $prevArch -ne "") {
            $env:SMALLTIDE_CUDA_ARCH = $prevArch
        } else {
            Remove-Item Env:SMALLTIDE_CUDA_ARCH -ErrorAction SilentlyContinue
        }
    }
}

if (-not (Test-Path $BuiltExe)) {
    throw "tsuki.exe not found at $BuiltExe. Run without -SkipBuild or build it first."
}

$latestSrc = Get-ChildItem -Path (Join-Path $RepoRoot "src") -Recurse -File |
    Sort-Object LastWriteTimeUtc -Descending | Select-Object -First 1
$exeItem = Get-Item $BuiltExe
if ($latestSrc -and $exeItem.LastWriteTimeUtc -lt $latestSrc.LastWriteTimeUtc) {
    Write-Host "[package] WARNING: tsuki.exe ($($exeItem.LastWriteTime)) is older than $($latestSrc.Name) ($($latestSrc.LastWriteTime))." -ForegroundColor DarkYellow
}

$archSuffix = if ($CudaArch) { "-$CudaArch" } else { "" }
$BundleName = "tsuki-v$Version-windows-x64$archSuffix"
$StageParent = Join-Path $OutDir "_stage_$BundleName"
$StageDir = Join-Path $StageParent "tsuki"

if (Test-Path $StageParent) {
    Remove-Item -Path $StageParent -Recurse -Force
}
New-Item -ItemType Directory -Force -Path $StageDir | Out-Null

# 1. Core runtime binary and top-level scripts/docs (intentionally omits Cargo.toml so install.ps1 uses prebuilt mode)
Copy-Item -Path $BuiltExe -Destination (Join-Path $StageDir "tsuki.exe")
foreach ($f in @("install.ps1", "tsuki-proxy.cmd", "run-tonight.cmd", "tsuki.env.example", "README.md")) {
    $src = Join-Path $RepoRoot $f
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $StageDir $f)
    }
}

# 2. Python waking-log proxy package (only .py files, never __pycache__)
$pyRoot = Join-Path $RepoRoot "tsuki"
Get-ChildItem -Path $pyRoot -Recurse -File -Filter "*.py" | ForEach-Object {
    $rel = $_.FullName.Substring($RepoRoot.Length + 1)
    $dst = Join-Path $StageDir $rel
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -Path $_.FullName -Destination $dst
}

# 3. Canaries (runtime JSON / JSONL only)
$canaryDst = Join-Path $StageDir "canaries"
New-Item -ItemType Directory -Force -Path $canaryDst | Out-Null
foreach ($cf in @("broad50_base_eval.json", "broad50_prompts.jsonl")) {
    $src = Join-Path $RepoRoot "canaries\$cf"
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $canaryDst $cf)
    }
}

# 4. Bundled RLVR / eval tasks (exclude local distilled_waking.jsonl)
$tasksDst = Join-Path $StageDir "tasks"
New-Item -ItemType Directory -Force -Path $tasksDst | Out-Null
Get-ChildItem -Path (Join-Path $RepoRoot "tasks") -File -Filter "*.jsonl" |
    Where-Object { $_.Name -ne "distilled_waking.jsonl" } |
    ForEach-Object {
        Copy-Item -Path $_.FullName -Destination (Join-Path $tasksDst $_.Name)
    }

# 5. 1-Night A/B starter kit
$exDst = Join-Path $StageDir "examples\try_1night"
New-Item -ItemType Directory -Force -Path $exDst | Out-Null
foreach ($ef in @("README.md", "run_1night_ab.ps1")) {
    $src = Join-Path $RepoRoot "examples\try_1night\$ef"
    if (Test-Path $src) {
        Copy-Item -Path $src -Destination (Join-Path $exDst $ef)
    }
}

$ZipPath = Join-Path $OutDir "$BundleName.zip"
if (Test-Path $ZipPath) { Remove-Item -Path $ZipPath -Force }

Write-Host "[package] Creating $ZipPath..." -ForegroundColor Yellow
Compress-Archive -Path $StageDir -DestinationPath $ZipPath -CompressionLevel Optimal
Remove-Item -Path $StageParent -Recurse -Force

$Hash = (Get-FileHash -Path $ZipPath -Algorithm SHA256).Hash.ToLowerInvariant()
$ShaPath = "$ZipPath.sha256"
"$Hash  $(Split-Path -Leaf $ZipPath)" | Set-Content -Path $ShaPath -Encoding ASCII

$SizeMB = [math]::Round((Get-Item $ZipPath).Length / 1MB, 2)
Write-Host ""
Write-Host "[package] Done!" -ForegroundColor Green
Write-Host "  Zip    : $ZipPath ($SizeMB MB)"
Write-Host "  SHA256 : $Hash ($ShaPath)"
