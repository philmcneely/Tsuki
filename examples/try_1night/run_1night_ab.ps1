param(
    [string]$BaseUrl = "http://127.0.0.1:8001",
    [string]$Model = "qwen4-35b-a3b",
    [string]$ModelDir = "..\smalltide\models\Qwen4-35B-A3B-NVFP4",
    [int]$GroupSize = 4,
    [int]$Concurrency = 4,
    [int]$MaxTokens = 3072,
    [switch]$Full,
    [switch]$KeepOverlay
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$TsukiBin = Join-Path $RepoRoot "target\release\tsuki.exe"
if (-not (Test-Path $TsukiBin)) {
    $BundledBin = Join-Path $RepoRoot "tsuki.exe"
    if (Test-Path $BundledBin) { $TsukiBin = $BundledBin }
}
if (-not (Test-Path $TsukiBin)) {
    throw "tsuki.exe not found at $TsukiBin. Run .\install.ps1 first."
}

$ResolvedModelDir = (Resolve-Path $ModelDir).Path
$OutDir = Join-Path $RepoRoot "runs\try_1night"
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$TrainTasks = Join-Path $RepoRoot "tasks\scale100_train.jsonl"
$EvalTasks  = Join-Path $RepoRoot "tasks\scale100_test.jsonl"
$Limit = if ($Full) { 0 } else { 16 }

$BeforeEval    = Join-Path $OutDir "before_eval.jsonl"
$TrainRollouts = Join-Path $OutDir "train_rollouts.jsonl"
$OverlayPath   = Join-Path $OutDir "overlay.safetensors"
$AfterEval     = Join-Path $OutDir "after_eval.jsonl"

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host " Tsuki 1-Night A/B Starter Kit (Pure Rust, Zero Python)" -ForegroundColor Cyan
Write-Host " BaseUrl : $BaseUrl  |  Model : $Model" -ForegroundColor Cyan
Write-Host " Mode    : $(if ($Full) { 'FULL scale100 (95 train / 48 test)' } else { 'QUICK demo (16 train / 16 test)' })  |  G=$GroupSize" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan

# 1. Health check & reset to Base weights
Write-Host "`n[1/6] Checking SmallTide server & resetting to Base weights..." -ForegroundColor Yellow
try {
    $null = Invoke-RestMethod -Uri "$BaseUrl/v1/models" -TimeoutSec 10
} catch {
    throw "Could not reach SmallTide at $BaseUrl. Start it first with: smalltide-cli serve <env file>"
}
try {
    $null = Invoke-RestMethod -Method Post -Uri "$BaseUrl/v1/overlay/reload" `
        -ContentType "application/json" -Body '{"overlay_path": null}' -TimeoutSec 60
} catch {
    Write-Host "  (Note: /v1/overlay/reload not available; assuming server started with base weights.)" -ForegroundColor DarkGray
}

# 2. A: Baseline held-out eval
Write-Host "`n[2/6] Running Baseline (A) held-out eval -> $BeforeEval" -ForegroundColor Yellow
& $TsukiBin collect `
    --base-url $BaseUrl --model $Model `
    --tasks $EvalTasks --out $BeforeEval `
    -G $GroupSize --concurrency $Concurrency --max-tokens $MaxTokens --seed 2026 --limit $Limit

# 3. Collect Night 1 training rollouts
Write-Host "`n[3/6] Collecting Night 1 training rollouts -> $TrainRollouts" -ForegroundColor Yellow
& $TsukiBin collect `
    --base-url $BaseUrl --model $Model `
    --tasks $TrainTasks --out $TrainRollouts `
    -G $GroupSize --concurrency $Concurrency --max-tokens $MaxTokens --seed 1000 --limit $Limit

# 4. Run 1-pass Method-B Woodbury Dream.
# The dream loads the model in its own process. If the GPU cannot hold it next to the server at
# $BaseUrl, tsuki stops that SmallTide server for the dream and starts it again afterwards.
$env:TSUKI_SERVER = $BaseUrl
Write-Host "`n[4/6] Running 1-Pass Method-B Woodbury Dream -> $OverlayPath" -ForegroundColor Yellow
& $TsukiBin dream `
    --model-dir $ResolvedModelDir `
    --rollouts $TrainRollouts `
    --out $OverlayPath

if (-not (Test-Path $OverlayPath)) {
    throw "Dream did not produce $OverlayPath (check if training rollouts had variance groups)."
}

# 5. Hot-reload overlay (~1.1s, zero downtime) & run After-1-Night eval
Write-Host "`n[5/6] Hot-reloading Night 1 overlay & running After (B) held-out eval..." -ForegroundColor Yellow
$ReloadBody = @{ overlay_path = $OverlayPath } | ConvertTo-Json -Compress
$ReloadResp = Invoke-RestMethod -Method Post -Uri "$BaseUrl/v1/overlay/reload" `
    -ContentType "application/json" -Body $ReloadBody -TimeoutSec 120
Write-Host "  Reload response: $($ReloadResp | ConvertTo-Json -Compress)" -ForegroundColor Green

& $TsukiBin collect `
    --base-url $BaseUrl --model $Model `
    --tasks $EvalTasks --out $AfterEval `
    -G $GroupSize --concurrency $Concurrency --max-tokens $MaxTokens --seed 2026 --limit $Limit

# 6. Paired statistical A/B comparison (bootstrap 95% CI + exact sign test)
Write-Host "`n[6/6] Paired A/B Comparison (Base A -> After 1 Night B):" -ForegroundColor Green
& $TsukiBin compare --a $BeforeEval --b $AfterEval

if (-not $KeepOverlay) {
    Write-Host "`nRestoring Base weights on SmallTide (pass -KeepOverlay to keep Night 1 loaded)..." -ForegroundColor DarkGray
    try {
        $null = Invoke-RestMethod -Method Post -Uri "$BaseUrl/v1/overlay/reload" `
            -ContentType "application/json" -Body '{"overlay_path": null}' -TimeoutSec 60
    } catch {}
}

Write-Host "`nDone! Artifacts saved in: $OutDir" -ForegroundColor Cyan
