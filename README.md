# Tsuki (月)


<p align="center"><strong>Serves by day. Learns by night.</strong></p>

**Tsuki** is a pure-Rust + CUDA continual RL & self-distillation engine built to pair seamlessly with **[SmallTide](https://github.com/raspy135/SmallTide)**. It turns your daytime chats, tool runs, fixes, and user corrections into a compact `6–32 MB` BF16 weight overlay overnight — using **only `+242–386 MiB` of dream buffers on top of the dream's own copy of the model ($O(1)$ in dataset token count)**; the dream sizes itself to the free VRAM and, when it cannot fit next to the server, stops the server for the night, **zero Python/PyTorch**, and **0% serving slowdown**.

> Benchmarked on **96 GB workstation GPUs (RTX PRO 6000)** and **128 GB unified-memory DGX Spark GB10**. Qwen4-35B-A3B full 40-layer continual RL runs **on the same GPU that serves the model**: when the GPU cannot hold the dream next to the running SmallTide server, Tsuki stops the server for the dream and starts it again afterwards. With the dream limited to 15,000 MiB of VRAM a complete dream peaked at `14.2 GiB`; limited to 9,200 MiB it peaked at `8.6 GiB` (see [Dreaming on the Same GPU as the Server](#dreaming-on-the-same-gpu-as-the-server)).

> **Memory correction (December 2026).** Earlier versions of this README said a dream costs only `+242–274 MiB` next to a running SmallTide server. That figure was the dream's own buffers. `tsuki dream` also loads **its own copy of the model** (up to `21.6 GiB` with every expert in VRAM), so it did not fit next to a server on small GPUs. This is fixed: the dream now sizes itself to the VRAM it has (FP8 dense weights, experts beyond VRAM streamed from system RAM), and when the GPU cannot hold it next to the server, it stops the SmallTide server, dreams, and starts the server again. A buffer-size bug that could overwrite `64 KiB` of neighbouring VRAM during a dream was fixed at the same time.

> **Model support.** **Qwen4-35B-A3B** is the supported model. **Inkling-2-Mini is unofficial and experimental**: `tsuki dream` runs on it (including `--peek` and `--fork-focus`), but in our December 2026 word-probability tests it learned far less per unit of canary drift than Qwen4-35B-A3B, and its defaults are not tuned. Use it to experiment, not for nightly use.

---

## Supported Hardware

**NVIDIA GPUs with 16 GB of VRAM or more. CUDA only.**

| | |
| :--- | :--- |
| **GPU** | NVIDIA, `16 GB+` VRAM |
| **Kernels built for** | RTX 50 series / RTX PRO Blackwell (`sm_120`), DGX Spark GB10 (`sm_121`), RTX 40 series (`sm_89`), RTX 30 series / RTX A-series (`sm_86`), A100 (`sm_80`) |
| **OS** | Windows, Linux (x86_64 and ARM64) |
| **Build** | Rust toolchain + NVIDIA CUDA Toolkit (`nvcc`), or unpack a prebuilt release zip |
| **Not supported** | AMD / ROCm GPUs, and NVIDIA cards below 16 GB |

- **AMD:** SmallTide itself runs on AMD GPUs, but Tsuki's dream kernels exist only in SmallTide's CUDA backend, so `tsuki dream` needs an NVIDIA card.
- **16 GB cards:** nothing special to set up. The GPU cannot hold the dream next to the server, so the dream stops the SmallTide server, runs alone and starts the server again. The experts that do not fit in VRAM are streamed from system RAM, which is fast when the RAM can hold all of them (`16.9 GiB`): plan for **32 GB of system RAM or more**.
- **Below 16 GB:** not supported, and SmallTide's smallest Qwen4 serving profile is the 16 GB one. The dream itself is sized to the free VRAM, and with the dream limited to 9,200 MiB it completed (see the measurements below), so a 10–12 GB card may work for dreaming.
- **What has actually been run:** RTX PRO 6000 (96 GB) and DGX Spark GB10. The small-VRAM figures were measured on the RTX PRO 6000 with the dream limited by `--vram-limit-mb`; a physical 16 GB card has not been tested yet.

---

## Why Tsuki + SmallTide?

| | PyTorch LoRA / GRPO | **SmallTide × Tsuki (Pure Rust)** |
| :--- | :--- | :--- |
| **Verified Hardware** | `48–80 GB+` (`41.61 GiB` peak on 30B; Qwen4-35B BF16 weights alone `~70 GB`) | **96 GB GPU & 128 GB DGX Spark** (a complete dream limited to 15,000 MiB of VRAM peaked at `14.2 GiB`; limited to 9,200 MiB, `8.6 GiB`) |
| **Extra Training VRAM** | **`+12.84 GiB`** (`41.61 GiB` peak, measured 30B PyTorch LoRA GRPO w/ grad ckpt) | **`+242–274 MiB`** (Qwen4-35B-A3B dream buffers on top of the model, $O(1)$ in tokens; `+386 MiB` with the default 1024-row chunks; `+610 MiB` on 30B Inkling-2-Mini) |
| **Compute Scaling** | $O(T^2)$ attention backprop × multi-epoch | **$O(1)$ per-token Method-B VJP · 1-pass closed-form** |
| **Runtime Stack** | Python + PyTorch + CUDA venv | **Single native Rust binary (zero Python)** |
| **Serving Overhead** | Runtime LoRA adapter matmul cost | **`0%` (direct BF16/FP8 merge at startup)** |
| **Long-Term Overlay Size** | Grows per adapter / checkpoint | **`≤ 32 MB` default** (configurable via `--max-stacked-rank`, e.g. `64` / `128` / `256` / `0`=uncapped + 14-gen rollback) |

---

## Dreaming on the Same GPU as the Server

A dream runs in its own process and loads the model itself. `tsuki dream` and the nightly `tsuki sleep` fit that to the GPU they run on:

1. **Room next to the server?** If the free VRAM holds the whole model (about `21 GiB`), the server keeps running and the dream runs beside it.
2. **If not, the server makes way.** A SmallTide server on this machine is stopped, the dream runs alone on the GPU, and the server is started again with the command line it was running with. Chat is unavailable for those minutes (the proxy answers chat requests with a short reply saying the model is dreaming); the nightly dream only starts once no request has arrived for `TSUKI_IDLE_MINS` minutes.
3. **The dream sizes itself to the VRAM it gets.** Dense weights load as FP8 (`2.18 GiB` instead of `4.34 GiB`), and the experts that do not fit in VRAM are streamed from system RAM by SmallTide's TideLM pager. On Windows the plan follows the VRAM budget the OS reports, and the dream gives up VRAM-resident experts instead of spilling into shared memory when another program takes VRAM.

| Complete dream, 12 sequences (14K context / 2.4K response tokens) | Limited to 15,000 MiB | Limited to 9,200 MiB |
| :--- | :--- | :--- |
| Peak VRAM while dreaming (GPU-wide increase) | `14,553 MiB` | `8,834 MiB` |
| Experts resident in VRAM | `61%` | `28%` |
| Dream time | `85 s` | `137 s` |
| Result (`tau` / live gain) | `1.0` / `+0.0317` | `1.0` / `+0.0314` |
| Server stopped → dream → server answering again | verified (answering `12 s` after the dream) | — |

- **Larger set:** 54 sequences (79K context / 44K response tokens) limited to 15,000 MiB took `414 s` at a `14,713 MiB` peak (`tau 1.25`, live gain `+0.0192`, live KL `0.0020`). With every expert in VRAM the same set took `365 s`.
- Measured on an RTX PRO 6000 with the dream limited by `--vram-limit-mb`; it has not yet been run on a physical 16 GB or 10 GB card.
- **System RAM matters.** The fast path keeps every expert (`16.9 GiB`) in pinned system RAM and swaps them into VRAM in place. Tsuki uses up to 60% of the RAM for this and always leaves 4 GiB free. With less RAM the rest is read from NVMe: on the 9,200 MiB run the first two stages took `201 s` instead of `23 s`.
- **Restart.** The server is found by its port (`--server <url>`, `TSUKI_SERVER`, default `http://127.0.0.1:8001`; `tsuki sleep` uses `--base-url`) and started again with the same command line, in its own console window on Windows. If it does not answer within 10 minutes, Tsuki prints the command to start it by hand. Stop-and-restart has been run on Windows; the Linux code path has not been run yet.

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--vram-limit-mb <N>` | free VRAM | Keep the whole dream process within `N` MiB of VRAM. |
| `--chunk <N>` | `1024` | Rows per forward / backward chunk. `256` lowers the dream buffers from `+386 MiB` to `+272 MiB` and is slower on small GPUs. |
| `--dense <auto\|fp8\|bf16>` | `auto` | Dense-weight precision while dreaming: BF16 when the whole model fits in VRAM that way, else FP8. |
| `--expert-ram-mb <N>` | up to 60% of RAM | System RAM for the experts outside VRAM. |
| `--keep-server` | off | Never stop the server (the dream then has to fit beside it). |
| `--stop-server` | off | Always stop and restart whatever serves at the server URL, also when it is not SmallTide. |
| `--server none` | — | Do not look at any server. |

---

## Benchmarks

### 1. Qwen4-35B-A3B-NVFP4 — Full-40L Multi-Night Continual RL (80 Dense Targets, Zero Coda Bias)

- **Memory & Throughput (RTX PRO 6000 96 GB; these runs used standalone mode next to the live `:8001` server, i.e. the dream held its own copy of the model — the figures below are the dream's extra VRAM on top of that copy)**:
  - `30K` ctx / `3.8K` resp (`12` waking-log OPSD episodes): **`+242.0 MiB`** extra VRAM
  - `169K` ctx / `123K` resp (`119` RLVR seqs — 32× more resp tokens): **`+256.0 MiB`** extra VRAM
  - `500K` ctx / `372K` resp (`323` RLVR seqs — 97× more resp tokens): **`+272.0 MiB`** extra VRAM
  - Stage 2B Method-B throughput: **`368–399 resp tok/s`** across all 40 layers
  - Overlay size: **`6.65 MiB`** (Night 1) → **`13.29 MiB`** (Night 2 stacked via `--init-overlay`; defaults to `≤ 32 MB` via `--max-stacked-rank 64`, configurable up to `128`/`256`/`0`=uncapped), merged in `~5.6s` at startup with **0% serving slowdown**
  - Natural depth allocation (zero artificial caps): **97.7%** of KL budget placed in mid/deep spine (`L15–L34`) on waking-log OPSD; peak SNR in `B5_L25-29` (`Night 1`) and `B6_L30-34` (`Night 2`) on RLVR.

- **Held-Out Unseen Quality (`scale100_test`, 48 Unseen Tasks × `G=8` = 384 Completions Each, Paired Task Bootstrap)**:

| Variant | Tool (24 unseen × 8 = 192) | Code (24 unseen × 8 = 192) | **Overall (384)** | Paired 95% CI / W–L | Blind `eval_gate` (10) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Base Qwen4-35B-A3B** | `163/192 (84.90%)` | `108/192 (56.25%)` | `271/384 (70.57%)` | baseline | `9/10 (0.900)` |
| **Tsuki Night 1 (`g8_n1`, `6.65 MiB`)** | `178/192 (92.71%)` **`+7.81 pts`*** | `111/192 (57.81%)` `+1.56 pts` | `289/384 (75.26%)` `+4.69 pts` | `[-1.04%, +10.16%]` · `17W/9L` | **`9/10 (0.920)`** |
| **Tsuki Night 2 On-Policy (`g8_n2`, `13.29 MiB`)** | **`186/192 (96.88%)`** **`+11.98 pts`** (**`9W/0L`**) | **`113/192 (58.85%)`** **`+2.60 pts`** (`8W/6L`) | **`299/384 (77.86%)`** **`+7.29 pts`*** | **`[+1.30%, +13.28%]` · `17W/6L`** | `8/10 (0.840, 0 loops)` |

*\*Statistically significant (paired task bootstrap 95% CI strictly above zero). On Tool, Night 2 achieves **23/24 unseen tasks at 100% (8/8)** with **zero regressions (`9W/0L`, 79% error reduction)** while Code improves monotonically across both nights (`56.25% → 57.81% → 58.85%`).*

### 2. 7-Night Continual RL & Unrelated Forgetting Curve (`Qwen4-35B-A3B-NVFP4`)

To test multi-night continual learning stability and general-knowledge retention across 7 consecutive nights (`N0 → N7`), we trained on **7 strictly disjoint nightly task batches** (`398` unique tasks / `387,092` response tokens across Code, Competition Math, and Tool-schema) and evaluated every night on:
1. **Unseen Held-Out Suite (`104` tasks)**: `40` Code (BigCodeBench + MBPP) + `40` Competition Math (MATH-500 L3–5) + `24` Tool-schema (`G=4` = `416` completions at `N0`, `N6`, `N7`; `G=2` = `208` completions at `N1–N5`).
2. **Unrelated Non-STEM Forgetting Suite (`100` questions, `temperature=0`)**: Stratified `MMLU-Pro` 10-option questions across 8 completely unrelated subjects (`law`, `history`, `philosophy`, `psychology`, `biology`, `economics`, `business`, `health`).

| Night | Train Tokens | Overlay Size | Extra VRAM | Code (`40`) | Math (`40`) | Tool (`24`) | **Held-Out Overall (`104`)** | Δ vs `N0` (`95% CI`, perm `p`) | **Unrelated MMLU-Pro (`100`, Agree)** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **N0 (Base, `G=4`)** | — | `0.00 MB` | — | `91.88%` | `86.25%` | `79.17%` | **`86.78%`** (`361/416`) | baseline | **`76/100`** (`100%`) |
| **N1 (`G=2`)** | `70.4K` | `8.31 MB` | **`+274.0 MiB`** | `87.50%` | `85.00%` | `81.25%` | `85.10%` (`177/208`) | `-1.68` (`[-6.01, +2.40]`, `p=0.51`) | **`76/100`** (`98%`) |
| **N2 (`G=2`)** | `71.6K` | `16.62 MB` | **`+274.0 MiB`** | `97.50%` | `88.75%` | `85.42%` | **`91.35%`** (`190/208`) | `+4.57` (`[+0.72, +8.65]`, `p=0.034`) | **`77/100`** (`97%`) |
| **N3 (`G=2`)** | `45.9K` | `24.92 MB` | **`+274.0 MiB`** | `96.25%` | `87.50%` | `89.58%` | **`91.35%`** (`190/208`) | `+4.57` (`[+0.48, +8.65]`, `p=0.046`) | **`76/100`** (`94%`) |
| **N4 (`G=2`)** | `41.0K` | `33.22 MB` | **`+274.0 MiB`** | `93.75%` | `87.50%` | `91.67%` | **`90.87%`** (`189/208`) | `+4.09` (`[+0.72, +7.45]`, `p=0.028`) | **`79/100`** (`93%`) |
| **N5 (`G=2`)** | `81.8K` | `41.52 MB` | **`+274.0 MiB`** | `98.75%` | `90.00%` | `83.33%` | **`91.83%`** (`191/208`) | `+5.05` (`[+1.44, +8.89]`, `p=0.013`) | **`74/100`** (`98%`) |
| **N6 (`r=120`, `G=4`)** | `56.4K` | `49.82 MB` | **`+274.0 MiB`** | `95.00%` | `89.38%` | `88.54%` | **`91.35%`** (`380/416`) | **`+4.57`** (`[+1.68, +7.93]`, **`p=0.0059`**) | **`76/100`** (`94%`) |
| **N7 (`r=140`, `G=4`)** | `20.1K` | `58.12 MB` | **`+274.0 MiB`** | **`95.00%`** | **`89.38%`** | **`90.62%`** | **`91.83%`** (`382/416`) | **`+5.05`** (`[+1.92, +8.41]`, **`p=0.0035`**) | **`76/100`** (`94%`) |
| *N7 (`r=128` SVD ablation, `G=4`)* | `20.1K` | `53.14 MB` | `+274.0 MiB` | `94.38%` | `88.12%` | `84.38%` | `89.66%` (`373/416`) | `+2.88` (`[-0.72, +6.49]`, `p=0.149`) | `76/100` (`94%`) |

Key takeaways:
- **Verified learning on the highest-precision endpoint (`N0 vs N7`, `r=140`, `416` completions each)**: Overall **`+5.05 pts`** (`86.78% → 91.83%`, 95% CI `[+1.92%, +8.41%]`, `17W/4L`, perm `p = 0.0035`); Unseen Tool **`+11.46 pts`** (`79.17% → 90.62%`, `6W/0L`, `p = 0.033`).
- **All-nights pooled (`N1..N7`, `1,456` completions vs `N0 416`, zero post-hoc filtering)**: **`+3.33 pts`** (`86.78% → 90.11%`, 95% CI `[+0.48%, +6.35%]`, perm `p = 0.0308`).
- **Net-zero degradation on unrelated general knowledge**: Non-STEM `MMLU-Pro 100` (`temp=0`) stayed at **`76/100 → 76/100`** across 7 nights (`74–79` range), with **`94/100` exact question-by-question agreement** with base (`+3 / -3` symmetric flips).
- **Exact $O(1)$ extra VRAM**: Identical **`+274.0 MiB`** across all 7 nights regardless of batch token count (`20K–82K`) or cumulative stacked rank (`20 → 140`).
- **In-place GPU merge (`0%` serving slowdown)**: Overlays merge directly into dense weights on GPU at startup / 1.1 s hot-reload, so inference latency and runtime VRAM do not grow with overlay rank.

### 3. Direct Head-to-Head: PyTorch LoRA Dr. GRPO vs. Tsuki Pure-Rust Method-B

Measured apples-to-apples on **Inkling-2-Mini 30B (All 48 Logical Layers)** using the **exact same `198,487` tokens (`128` trajectories, `16` variance groups, `rank=16`)** and evaluated on the exact same SmallTide server (`mean@8`):

| Metric | PyTorch LoRA Dr. GRPO (4 epochs, grad ckpt) | **Tsuki Pure-Rust Method-B (1 pass)** | Difference |
| :--- | :---: | :---: | :---: |
| **Extra Training VRAM** | `+12.84 GiB` (`41.61 GiB` peak) | **`+0.60 GiB`** (`+610 MiB`, `18.48 GiB` peak\*) | **`21.6×` less extra VRAM** |
| **Training Wall Time** | `6,758 s` (`112.6 min` · `1,580 s/epoch`) | **`285.3 s`** (`4.8 min`) | **`23.7×` faster** |
| **Overlay Size** | `17.16 MB` (`126` LoRA targets) | **`6.57 MB`** (`40` LoRA targets) | **`2.6×` smaller** |
| **In-Distribution (`night1`, 144)** | `56.94% → 63.19%` (`+6.25 pts`) | `56.94% → 61.81%` (`+4.86 pts`) | `-1.39 pts` |
| **Held-Out Unseen (`test32`, 256)** | `57.81% → 55.47%` (`-2.34 pts`) | `57.81% → 58.59%` (`+0.78 pts`) | `+3.12 pts` |

*\*`18.48 GiB` peak reflects 100% VRAM-resident MoE experts when running on a 96 GB GPU (`17.88 GiB` full-resident base + `+610 MiB` Tsuki). SmallTide's TideLM pager can stream cold experts from RAM/NVMe for smaller VRAM budgets (fixed non-paged memory is `~4.8 GiB` dense + `+242–274 MiB` Tsuki on Qwen4-35B-A3B, and `~2.2 GiB` dense + `+610 MiB` Tsuki on Inkling-2-Mini; for the measured 16 GB-profile dream see [Sharing the model with the server](#sharing-the-model-with-the-server-tsuki-serve)).*

*Note on Qwen4-35B-A3B PyTorch GRPO: BF16 dequantized weights alone require `~70 GB` VRAM before activations/gradients/optimizer states (cannot fit alongside a live server even on a 96 GB GPU, and OOMs 24–48 GB cards), and no official HuggingFace `modeling_qwen4.py` exists yet — highlighting why native SmallTide × Tsuki (`+242–274 MiB` extra VRAM, pure Rust) unlocks continual RL alongside serving on workstation GPUs.*

- **Inkling-2-Mini `scale100_test` (`mean@8`, 384 completions, `487K` train tokens, `+610 MiB` $O(1)$ VRAM)**: Tool **`+8.33 pts`** (`68.2% → 76.6%`, `95% CI [+1.0%, +17.2%]`, statistically significant).

---

## Try It in 1 Command (1-Night A/B Starter Kit, ~15 min)

Want to reproduce an end-to-end **Before vs. After (1-Night A/B)** continual RL test yourself — with **zero external dataset downloads and zero Python**?

Tsuki ships with bundled verifiable coding & tool-calling suites (`tasks/scale100_train.jsonl`, `tasks/scale100_test.jsonl`, `tasks/specialist_train.jsonl`, `tasks/seed_coding_tool.jsonl`) and a turnkey 1-night A/B script (`examples/try_1night/`):

```bash
# Linux / NVIDIA DGX Spark (quick 15-min A/B demo: 16 train / 16 unseen test, G=4):
chmod +x examples/try_1night/run_1night_ab.sh
./examples/try_1night/run_1night_ab.sh --model-dir ../smalltide/models/Qwen4-35B-A3B-NVFP4

# Full published scale100 A/B benchmark (95 train / 48 unseen test):
./examples/try_1night/run_1night_ab.sh --model-dir ../smalltide/models/Qwen4-35B-A3B-NVFP4 --full
```

```powershell
# Windows PowerShell (quick 15-min A/B demo):
.\examples\try_1night\run_1night_ab.ps1 -ModelDir ..\smalltide\models\Qwen4-35B-A3B-NVFP4

# Full published scale100 A/B benchmark:
.\examples\try_1night\run_1night_ab.ps1 -ModelDir ..\smalltide\models\Qwen4-35B-A3B-NVFP4 -Full
```

It automatically runs: **Base Held-Out Eval (A)** → **Night 1 Rollouts (`tsuki collect`)** → **1-Pass Method-B Dream (`tsuki dream`, `+272–386 MiB` on top of the model)** → **1.1 s Hot-Reload** → **After-1-Night Eval (B)** → **Paired Bootstrap 95% CI & Sign Test (`tsuki compare`)**.  
See **[examples/try_1night/README.md](examples/try_1night/README.md)** for standalone SmallTide + Tsuki build instructions and **[docs/DESIGN.md](docs/DESIGN.md)** for the full architecture & mathematical specification.

---

## Quick Install for SmallTide Users (Windows & Linux / DGX Spark)

### Prerequisite — SmallTide Next to Tsuki (Optional for Build)

Tsuki builds its own copy of SmallTide's Rust/CUDA engine, fetched at the commit pinned in `Cargo.toml`, so it does not matter which SmallTide version you run or whether you installed it with `git` or from a zip. Your SmallTide folder (`../smalltide`, if present) is used for its `.env` presets and models (and on Windows source builds, to optionally rebuild your local `smalltide-cli` when it is not running). Any SmallTide server with overlay support loads Tsuki's overlays; at most a newer convenience such as hot reload of some targets may be missing.

**From Git (recommended for easy updates):**
```bash
git clone https://github.com/raspy135/SmallTide.git smalltide
git clone https://github.com/raspy135/Tsuki.git tsuki
cd tsuki
```

**Or from a prebuilt Release Zip (no Rust / CUDA compiler needed):** download `tsuki-v*-windows-x64.zip` (or Linux zip) from GitHub Releases, unpack it next to `smalltide`, enter the unpacked `tsuki` folder, and run `.\install.ps1` (`./install.sh` on Linux). The installer detects the bundled `tsuki.exe` / `tsuki` binary and skips compilation automatically.

### Step 1 — Run the One-Command Installer

**Windows (PowerShell):**
```powershell
.\install.ps1
```

**Linux x86_64 & ARM64 / NVIDIA DGX Spark (`sm_121`):**
```bash
chmod +x install.sh && ./install.sh
```
*(Live-verified on NVIDIA DGX Spark GB10 `aarch64` Linux: builds in ~57s and runs full-40L Qwen4-35B-A3B Method-B Stage 2B at `249 resp tok/s`, completing a full 20K-token dream in 5.5 minutes.)*

What `install.ps1` / `install.sh` does automatically:
1. Detects your NVIDIA GPU compute capability (`sm_XX`) and builds `target/release/tsuki` (`tsuki.exe` on Windows) — pure Rust, zero Python (or uses the bundled `tsuki` / `tsuki.exe` directly when installed from a prebuilt release zip).
2. Windows source builds: rebuilds your local `smalltide-cli` if `../smalltide/Cargo.toml` is present and it is not running (`-SkipSmallTideRebuild` turns this off; a failure is only a warning, since Tsuki does not need it).
3. Initializes `overlays/current/`, `skills/`, `reports/`, `tasks/`, and `data/waking_logs/`.
4. Wires `SMALLTIDE_OVERLAY=<tsuki>/overlays/current/overlay.safetensors` into your SmallTide `.env.qwen4*` preset (creating a `.bak` backup first; skipped with a warning if SmallTide is not found). If no dream has run yet, SmallTide gracefully starts with base weights.
5. Writes Tsuki's settings file `tsuki.env` (or preserves your existing `tsuki.env` on update). The waking-log proxy starts the nightly dream at `00:00` once no request has arrived for 20 minutes; nothing is registered with Windows Task Scheduler or `cron`.

**Updating an existing Git install:**
```powershell
git pull
.\install.ps1     # or ./install.sh on Linux — keeps your tsuki.env, overlays, and logs
```
*(If an older checkout modified `Cargo.lock` locally before SmallTide was pinned in `Cargo.toml`, run `git checkout -- Cargo.lock` once before `git pull`.)*

Optional flags:
```powershell
# Windows
.\install.ps1 -SmallTideDir C:\path\to\smalltide -DreamTime 02:30 -IdleMins 20
.\install.ps1 -NoSchedule      # Nightly dream off (TSUKI_DREAM_AT=off)
.\install.ps1 -NoEnvPatch      # Don't touch SmallTide .env files
.\install.ps1 -SkipSmallTideRebuild  # Don't rebuild ../smalltide's smalltide-cli.exe
```
```bash
# Linux / DGX Spark
./install.sh --smalltide-dir ../smalltide --dream-time 02:30 --idle-mins 20
./install.sh --no-schedule     # Nightly dream off (TSUKI_DREAM_AT=off)
./install.sh --no-env-patch    # Don't touch SmallTide .env files
./install.sh --skip-build      # Skip cargo build
```

### Step 2 — Start SmallTide with Automatic Overlay Loading

Start the SmallTide server as you always do. The installer has already put `SMALLTIDE_OVERLAY` into your `.env` preset, so the server loads the latest promoted overlay by itself:
```powershell
cd C:\path\to\smalltide
.\target\release\smalltide-cli.exe serve .env.qwen4.rtx-pro-6000
```
Or pass `--overlay auto` (or an explicit path) on the CLI at any time:
```powershell
.\target\release\smalltide-cli.exe serve .env.qwen4.rtx-pro-6000 --overlay auto
```

At startup you will see:
```text
[qwen4-overlay] Applied 50/50 LoRA deltas from ...\overlays\current\overlay.safetensors in 5603 ms
```
Overlays are merged directly into the weights before BF16 upload / FP8 row quantization — **0% runtime inference overhead**. Whenever a nightly dream promotes a new overlay (or you run `tsuki rollback`), Tsuki automatically calls SmallTide's **`POST /v1/overlay/reload`** endpoint to hot-swap all 80 dense targets directly on GPU in **~1.1 seconds** with **zero downtime** and no server restart needed.

### Step 3 — Run the Waking-Log Proxy (Logs the Day, Starts the Nightly Dream)

```powershell
.\tsuki-proxy.cmd
```
```bash
./tsuki-proxy.sh
```
Point your agent/client at `http://127.0.0.1:8000` (which forwards cleanly to SmallTide on `:8001`) and leave the proxy running. Add `#nolearn` to any message you want excluded; PII (emails, paths, API keys) is automatically redacted during distillation.

The proxy does two jobs:

1. **By day** it records the conversations that pass through it (`data/waking_logs/<user>/YYYY-MM-DD.jsonl`). They are what the night learns from.
2. **At night** it starts the dream. Once a day, after `TSUKI_DREAM_AT`, as soon as no request has arrived for `TSUKI_IDLE_MINS` minutes, it runs `tsuki sleep` in the Tsuki folder and writes its output to `reports/sleep_<date>.log`. No Windows Task Scheduler or `cron` entry is involved.

#### Settings: `tsuki.env`

All settings are `TSUKI_*` variables in `tsuki.env` in the Tsuki folder (the installer creates it from [`tsuki.env.example`](tsuki.env.example)). Edit the file and restart the proxy.

| Variable | Default | Meaning |
| :--- | :--- | :--- |
| `TSUKI_PROXY_LISTEN` | `0.0.0.0:8000` | Address and port the proxy accepts requests on. `0.0.0.0` means every network interface of this PC; `127.0.0.1` means this PC only. |
| `TSUKI_SERVER` | `http://127.0.0.1:8001` | The model server requests are forwarded to. The nightly dream uses the same server. |
| `TSUKI_LOG_DIR` | `data/waking_logs` | Where the daily conversation logs are written. |
| `TSUKI_REDACT` | none | Regular expression; matching text is replaced by `[REDACTED]` in the logs. Join several with `\|`. |
| `TSUKI_USER_KEYS` | none | `KEY=USER,KEY=USER`: files the conversations of the client using API key `KEY` under `USER`. |
| `TSUKI_LOG_USERS` | everyone | Comma-separated users to log; nobody else is logged. |
| `TSUKI_IGNORE_USERS` | none | Comma-separated users that are never logged. |
| `TSUKI_ROUTE_<NAME>` | none | Optional multi-upstream route: `<match>\|<upstream_url>\|<target_model>\|<api_key_or_$ENV>`. Requests whose `"model"` matches are forwarded there (and logged for overnight learning); everything else goes to `TSUKI_SERVER`. |
| `TSUKI_ROUTES_FILE` | none | Path to a JSON file of route objects (`match`, `upstream`, `model`, `api_key`, optional `auth_header`/`extra_headers`). |
| `TSUKI_DREAM_AT` | `00:00` | Local time (`HH:MM`) from which the nightly dream may start. `off` turns it off. |
| `TSUKI_IDLE_MINS` | `20` | Minutes without a request before the dream starts. |
| `TSUKI_DREAM_WINDOW_HOURS` | `2` | How long after `TSUKI_DREAM_AT` the proxy keeps waiting for a quiet moment to start. After that the night is skipped. |
| `TSUKI_DREAM_REPLY` | an English sentence | What chat clients are told while a dream runs. |
| `TSUKI_MODEL` / `TSUKI_MODEL_DIR` | Qwen4-35B-A3B in `../smalltide/models/` | Model name on the server and model folder for the dream. |
| `TSUKI_SLEEP_ARGS` | none | Extra options for the nightly `tsuki sleep`. |

```ini
# tsuki.env: this PC only, on port 9000, a SmallTide server on port 8002, dream after 02:30
TSUKI_PROXY_LISTEN=127.0.0.1:9000
TSUKI_SERVER=http://127.0.0.1:8002
TSUKI_DREAM_AT=02:30

# Optional: route smarter external models through the proxy so Tsuki logs and learns from them too
TSUKI_ROUTE_SMART=smart|https://openrouter.ai/api/v1|anthropic/claude-sonnet-4|$OPENROUTER_API_KEY
TSUKI_ROUTE_DEEPSEEK=deepseek-*|https://api.deepseek.com||$DEEPSEEK_API_KEY
```

- **Multi-upstream routing:** Routes match the OpenAI `"model"` field by exact alias (`smart`) or glob (`deepseek-*`, `gemini/*` with `{suffix}` model rewriting). Route API keys resolve `$ENV_VAR` / `env:ENV_VAR`, are never exposed in logs or `/tsuki/stats`, and are automatically redacted if echoed in errors. Literal aliases are merged into `GET /v1/models`, and external routes keep working even while the local GPU is dreaming.

- **Order of precedence:** an environment variable of the same name wins over `tsuki.env`, and an option on the proxy's command line (`python -m tsuki proxy --help`) wins over both.
- **The default is open to your local network.** With `0.0.0.0`, any machine that can reach this PC can use the model through the proxy, and those conversations are logged too. The proxy does not ask for a password: API keys only decide whose log a conversation goes into. Set `TSUKI_PROXY_LISTEN=127.0.0.1:8000` unless other machines are meant to connect.
- **The proxy has to be running for the night to happen.** If it is not running at `TSUKI_DREAM_AT`, the dream starts when the proxy comes up within the window, or not at all that night. A dream that fails is not started again the same night. `tsuki-proxy.cmd --dream-now` (`./tsuki-proxy.sh --dream-now`) starts the proxy and a dream right away, whatever the time and traffic; `.\run-tonight.cmd` runs one without the proxy.
- **While a dream runs,** the proxy does not pass chat requests on: it answers each one at once with an ordinary reply (`200`, streamed when the request asks for a stream) whose text is `TSUKI_DREAM_REPLY`, and the header `X-Tsuki-Dreaming: 1`. These replies are not logged. Other requests are passed on; if the model server is stopped for the dream they get `503` with `Retry-After: 60`. A client that checks in on a timer counts as traffic: set `TSUKI_IDLE_MINS` below its interval, or the dream never finds a quiet moment. `http://127.0.0.1:8000/tsuki/stats` shows whether a dream is running and when the last one ran.
- **Upgrading from an earlier install:** the nightly job that earlier versions registered (Windows task `TsukiNightlyDream`, or the tagged `crontab` line on Linux) is removed when the proxy starts, so the dream does not run twice. With `TSUKI_DREAM_AT=off` the proxy leaves it alone.
- The proxy is the one part of Tsuki that runs on Python (`python -m tsuki proxy`, standard library only): Python 3.11 or newer has to be on `PATH`.

---

## Everyday CLI Commands

```powershell
# Check active overlay, version history, skills count & idle status
.\target\release\tsuki.exe status

# Run a full overnight cycle manually right now (distill -> self-distill -> Method-B dream -> Eval Gate -> promote)
.\run-tonight.cmd
# Or explicitly:
.\target\release\tsuki.exe sleep --opsd --auto-promote --consolidate-skills

# View or consolidate self-distilled skills (skills/DISTILLED_SKILLS.md & QUICK_DREAM_PROMPT.md)
.\target\release\tsuki.exe skills show
.\target\release\tsuki.exe skills consolidate --base-url http://127.0.0.1:8001 --model qwen4-35b-a3b

# Go back to the overlay that was active before the current one was promoted
# (or to the base model if there was none). Run it again to go back one more.
.\target\release\tsuki.exe rollback

# Nightly dream: started by the proxy (TSUKI_DREAM_AT / TSUKI_IDLE_MINS in tsuki.env).
# Is a dream running, when did the last one run:
curl http://127.0.0.1:8000/tsuki/stats
```

---

## Manual Training with Custom Datasets

You don't have to rely only on daytime proxy logs — you can feed your own JSONL datasets directly into Tsuki at any time.

### Option A — Bring Your Own Scored Rollouts or Preference Pairs (`--rollouts`)

Provide a JSONL file where each line is a scored completion grouped by `task_id` (requires at least one positive and one negative sample per `task_id`, e.g., RLVR pass/fail groups or DPO-style chosen/rejected pairs):

```json
{"task_id": "t1", "messages": [{"role": "user", "content": "Write fizzbuzz in Rust."}], "content": "fn main() { ... }", "passed": true, "reward": 1.0}
{"task_id": "t1", "messages": [{"role": "user", "content": "Write fizzbuzz in Rust."}], "content": "broken code", "passed": false, "reward": 0.0}
```

Optional fields per row: `"tools"` (OpenAI tool schemas), `"reasoning_content"` (thinking trace), `"tool_calls"` (OpenAI tool call array), `"finish_reason"` (rows with `"finish_reason": "length"` are automatically filtered out), and optional process/step-level credit assignment (`"step_advantages": [{"text": "...", "advantage": 1.0}]`, `"span_advantages": [{"start_char": 0, "end_char": 120, "advantage": -0.8}]`, or `"token_advantages": [...]`). Nested `{"task_id": "t1", "messages": [...], "samples": [...]}` format is also supported.

> **Inkling-2-Mini default RSI mode (unofficial, experimental):** On Inkling-2-Mini, `tsuki dream` and `tsuki sleep` enable all **108 low-VRAM targets** by default (`wo_ud`, `gate_attn`, 24 `mlp.gate` MoE routers, and 36 Loop Core `controllers.mlp.{down,gain,forget}` matrices; `+688 MiB` peak extra VRAM, 0% serving slowdown) with gentle high-volume defaults (`--step-scale 0.45`, `--ridge-mult 0.75`, `--max-block-share 0.45`, `--max-can-kl 0.0010`). Pass `--no-rsi-targets` for the faster 48-target baseline.

Run a single-pass full-40L closed-form dream directly on your file:

```powershell
.\target\release\tsuki.exe dream `
  --model-dir "C:\path\to\smalltide\models\Qwen4-35B-A3B-NVFP4" `
  --rollouts .\my_rollouts.jsonl `
  --out .\overlays\custom_run\overlay.safetensors
```

To continue training on top of an existing overlay (multi-round RL, auto-compressed to `≤ 32 MB`), add `--init-overlay .\overlays\custom_run\overlay.safetensors`.

### Option B — Generate & Auto-Verify Rollouts from Your Own Task Suite (`collect` → `dream`)

If you have prompts with automated tests (`python_test`, `rust_test`, `tool_schema`, `json_schema`, `exact_match`), Tsuki can sample rollouts from SmallTide (or any OpenAI-compatible server), verify them in pure Rust, and train in two commands:

```json
{"id": "my_py_1", "verifier": "python_test", "messages": [{"role": "user", "content": "Write `def add(a, b): ...`"}], "test_code": "assert add(2, 3) == 5"}
{"id": "my_tool_1", "verifier": "tool_schema", "messages": [{"role": "user", "content": "Read src/main.rs"}], "tools": [...], "require_tool_call": true, "expected_tool": "fs_read", "expected_args": {"path": "src/main.rs"}}
```

```powershell
.\target\release\tsuki.exe collect `
  --base-url http://127.0.0.1:8001 --model qwen4-35b-a3b `
  --tasks .\my_tasks.jsonl --out .\data\my_rollouts.jsonl -G 4 --max-tokens 3072

.\target\release\tsuki.exe dream `
  --model-dir "C:\path\to\smalltide\models\Qwen4-35B-A3B-NVFP4" `
  --rollouts .\data\my_rollouts.jsonl `
  --out .\overlays\custom_run\overlay.safetensors
```

### Option C — Self-Distillation / Hindsight Episodes (`--opsd-tasks`)

Feed curated prompt + `observed_response` + `skill_rule` / `hindsight_note` episodes for On-Policy Self-Distillation (optionally combined with `--rollouts` via `--hybrid-rlvr`):

```powershell
.\target\release\tsuki.exe dream `
  --model-dir "C:\path\to\smalltide\models\Qwen4-35B-A3B-NVFP4" `
  --opsd-tasks .\my_opsd.jsonl `
  --out .\overlays\custom_opsd\overlay.safetensors
```

### Load Your Custom Overlay in SmallTide

```powershell
# Load directly without touching overlays\current
.\smalltide-cli.exe serve .env.qwen4.rtx-pro-6000 --overlay C:\path\to\tsuki\overlays\custom_run\overlay.safetensors
```

Or copy it to `overlays\current\overlay.safetensors` to use `--overlay auto`.

---

## Architecture Overview

> Full mathematical derivation, layer targets, and hardware profiles: **[docs/DESIGN.md](docs/DESIGN.md)**

1. **Waking-Log Reverse Outcome Linker (`distiller.rs`) & Local AI Self-Distillation (`self_distill.rs`)**:
   - Single-pass reverse-chronological `tool_call_id` linking detects `user_correction`, `tool_recovery`, `tool_failure`, `tool_success`, and `loop_retry_abort` episodes in `< 0.1s`, redacts PII / `#nolearn`, and uses the local model to distill reusable skills (`skills/DISTILLED_SKILLS.md`) and clean hindsight guidance.
2. **Method-B Full-Layer Token-Local VJP + Null-Space Woodbury (`dream_qwen4.rs` / `dream.rs`)**:
   - **Phase 0**: On-GPU Canary null-space basis `U0` protecting general capabilities.
   - **Stage 1**: On-GPU null-space activation sketch `Q_l` + exact Top-64 sparse unembed & `final_hc_mixer` pullback.
   - **Stage 2B**: Exact per-layer Token-Local VJP (cuts $O(T^2)$ attention backward; keeps exact Shared Expert + NVFP4 Top-8 MoE + Hyper-Connection VJP) + closed-form Woodbury solve + Eckart-Young SVD rank compression.
   - **Stage 3 & 4**: Symmetric 8-block Equal-KL Method X QP + Hard Canary KL Ray Line Search + Live-Route MoE Audit.
3. **Versioned Overlay Store & Eval Gate (`store.rs`, `overlay.rs`)**:
   - Automatic gating: every promotion records each check as passed, failed or skipped, and the morning report lists them. The nightly cycle checks the dream's own numbers (a KL-safe step was found, the gain on the night's episodes is positive, the BF16 serve-time audit is within budget); the held-out regression check runs only when you give `tsuki promote` both result files (`--base-eval-jsonl`, `--cand-eval-jsonl`) and is reported as skipped otherwise. An overlay without a readable `summary.json` is rejected unless you pass `--force`.
   - Configurable Eckart-Young SVD stacking cap (`--max-stacked-rank 64` default `≤ 32 MB`, or `128`/`256`/`0`=uncapped), 14-generation auto-rotation, Markdown morning reports (`reports/<version>.md`), and instant atomic `tsuki rollback`.

### Why Extra VRAM Is $O(1)$ in Dataset Token Count $N$

Standard backprop RL / LoRA GRPO stores per-layer forward activations across sequence length $T$ (and optimizer states $2 \times$ trainable parameters) across multiple epochs. Tsuki avoids both:

1. **Chunk-local streaming ($O(C)$ activation scratch, $C = 256$)**: Each trajectory is processed in fixed chunks of $C = 256$ tokens. Because Method-B cuts cross-token attention backward ($O(T^2)$), each chunk's per-layer VJP (`L39 → L0`) runs immediately and reuses the same GPU scratch buffers before the next chunk begins.
2. **Fixed-size sufficient statistics ($O(1)$ in $N$)**: Across all $N$ dataset tokens and all sequences, Tsuki accumulates only fixed-shape matrices per target $(d_{\text{out}}, d_{\text{in}})$ in the Canary null-space basis $Q \in \mathbb{R}^{d_{\text{in}} \times k}$ ($k = 64$):
   $$G = \sum_{t=1}^{N} w_t\, x_t^{(Q)} {x_t^{(Q)}}^\top \in \mathbb{R}^{k \times k}, \qquad R = \sum_{t=1}^{N} a_t w_t\, \delta y_t\, {x_t^{(Q)}}^\top \in \mathbb{R}^{d_{\text{out}} \times k}$$
   Neither $G$ nor $R$ grows with dataset size $N$, and solving $(G + \lambda I) C^\top = R^\top$ requires no Adam momentum/variance buffers.
3. **Total extra Dream VRAM** is therefore strictly independent of dataset token count $N$:
   $$\text{VRAM}_{\text{extra}} = \underbrace{\sum_{\ell, m} \left(k^2 + d_{\text{out}} k + d_{\text{in}} k\right) \cdot 4\text{ B}}_{\text{fixed stats } (G, R, Q) \approx 54\text{ MiB on Qwen4 80 targets}} + \underbrace{\mathcal{O}(C \cdot d_{\text{model}})}_{\text{reusable chunk VJP scratch } \approx 188\text{ MiB}}$$
   *(The small `+242 MiB → +272 MiB` step between our `30K` and `500K` runs came solely from raising `--max-seq-len` from `2560` to `3584` for the single longest sequence's KV/sketch slice, not from the `16×–97×` increase in total tokens $N$.)*

---

## Limitations & Ongoing Work

- **Ceiling effects on high-baseline suites**: On the 7-night benchmark above, base Qwen4-35B-A3B already scored `91.88%` on Code (`BigCodeBench + MBPP`) and `86.25%` on `MATH-500 L3–5`, so most improvement appeared as a step-up by Night 2 followed by a high plateau (`91.35%–91.83%`). A lower-baseline (`~50%`) 7-night continual-climb evaluation on harder LiveCodeBench Medium + Omni-MATH tasks with a pre-registered task-clustered slope test is currently running.
- **Long-horizon overlay compression**: Uncompressed rank stacking (`--max-stacked-rank 0`) reached `91.83%` at `N7 (r=140, 58.1 MB)` whereas unweighted Frobenius SVD compression at `r=128` scored `89.66%` (`-2.16 pts` directional gap). Because overlays merge directly into dense weights on GPU (`0%` serving slowdown regardless of rank, and dense delta size is strictly bounded by matrix dimensions), uncapped stacking works well across weeks; activation/Fisher-weighted SVD compression for multi-month budgets is planned.
- **Single-seed / engine scope**: Current multi-night runs are single-seed on `Qwen4-35B-A3B` and `Inkling-2-Mini 30B` via SmallTide. Multi-seed replications and lightweight overlay/tap adapters for additional inference engines are on the roadmap.

---

## License

MIT
