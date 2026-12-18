# Tsuki (月) — Architecture & Mathematical Design Specification

> **Serves by day. Learns by night.**  
> **Tsuki** is a **pure-Rust + CUDA** continual RL and on-policy self-distillation engine built natively on top of **[SmallTide](https://github.com/raspy135/SmallTide)**. It converts daytime waking logs or verifiable RLVR rollouts into a compact BF16 weight overlay overnight using **`+0.24–0.27 GiB` extra VRAM ($O(1)$ in dataset tokens and sequence length)**, **zero Python/PyTorch**, and **0% serving latency overhead**.

---

## 1. Motivation & Design Principles

Standard post-training frameworks (`verl`, `OpenRLHF`, `TRL` + `PEFT`/LoRA GRPO) assume multi-GPU clusters or `48–80 GB+` of dedicated training memory because full backpropagation stores:
1. Per-layer forward activations across sequence length $T$ and batch size ($O(L \cdot T)$),
2. $O(T^2)$ attention backward intermediates, and
3. FP32 optimizer states ($2\times$ trainable parameters) + gradients across multiple epochs.

On a `35B`-parameter MoE model such as **Qwen4-35B-A3B-NVFP4**, BF16 weights alone require `~70 GB` before activations or optimizer states — making PyTorch GRPO impossible on 16–48 GB GPUs and unable to run alongside a live serving engine even on a 96 GB workstation GPU.

**Tsuki** takes a fundamentally different path tailored for single-GPU local workstations (Windows & Linux / NVIDIA DGX Spark):

| Design Principle | Implementation in Tsuki |
| :--- | :--- |
| **Pure Rust + CUDA** | Links directly against SmallTide's native Rust/CUDA inference crates (`smalltide-model-qwen4`, `smalltide-model-inkling2`, `smalltide-backend-cuda`). Single compiled binary, zero Python runtime. |
| **Strictly $O(1)$ Extra VRAM** | Processes trajectories in fixed `C = 256`-token chunks and accumulates fixed-shape low-rank sufficient statistics $(G, R)$ in a Canary null-space basis ($k = 64$). Extra Dream VRAM stays flat at **`+242–274 MiB`** whether dreaming on `30K` or `500K+` tokens. |
| **1-Pass Closed-Form Method-B** | Cuts $O(T^2)$ attention backward while preserving exact token-local VJP through Shared Experts, NVFP4 Top-8 MoE experts, and Hyper-Connections, then solves the ridge-regularized Woodbury system in closed form in a single pass. |
| **Canary Protection & Zero Forgetting** | Projects updates into the null space of general-capability canary activations (`U0`), allocates per-block KL via symmetric Method X QP, verifies live KL with a ray line search + live-route MoE audit, and gates promotion against regressions. |
| **0% Serving Overhead & 1.1 s Hot-Swap** | Exports compact BF16 LoRA overlays (`~8 MB/night`) that SmallTide merges directly into dense GPU weights at startup or live via `POST /v1/overlay/reload` (`~1.1 s`, zero downtime). |

---

## 2. End-to-End System Architecture

```mermaid
flowchart LR
    U["Daytime User / Agent"] --> P["tsuki-proxy (:8000, optional)"]
    P --> S["SmallTide Server (:8001)"]
    P -->|"JSONL waking logs"| D["distiller.rs + self_distill.rs"]
    T["RLVR Task Suite (tasks/*.jsonl)"] --> C["collect.rs (OpenAI + Pure-Rust Verifiers)"]
    S <-->|"G rollouts/task"| C
    D -->|"OPSD episodes + skills"| M["dream_qwen4.rs / dream.rs (Method-B Woodbury)"]
    C -->|"Filtered variance rollouts"| M
    M -->|"overlay.safetensors (~8 MB)"| G["store.rs (Eval Gate + Versioning + Rollback)"]
    G -->|"POST /v1/overlay/reload (~1.1s)"| S
```

### Real Repository Layout (`src/`)

```text
tsuki/
├── Cargo.toml                     # Pure-Rust package pinning SmallTide engine crates at a tested commit
├── install.ps1 / install.sh       # Auto-detects sm_XX, builds release binary, wires .env & schedule
├── run-tonight.cmd / .sh          # One-command full overnight sleep cycle
├── tsuki-proxy.cmd / .sh          # Lightweight daytime waking-log proxy (:8000 -> :8001)
├── src/
│   ├── main.rs                    # CLI: distill, skills, collect, eval, dream, sleep, promote, rollback, status, schedule, compare
│   ├── dream_qwen4.rs             # Qwen4-35B-A3B full-40L Method-B VJP + Null-Space Woodbury + Method X QP + Live-Route Audit
│   ├── dream.rs                   # Inkling-2-Mini 30B (48 logical layers) Method-B Woodbury trainer
│   ├── pullback.rs                # Sparse Top-64 unembed & final Hyper-Connection mixer exact pullback
│   ├── linalg.rs                  # Pure-Rust SVD / QR / Cholesky / Woodbury solvers & deterministic RNG
│   ├── overlay.rs                 # BF16 LoRA safetensors export, rank stacking & Eckart-Young SVD compression
│   ├── collect.rs                 # Concurrent OpenAI rollout collector & deterministic temp=0 evaluator
│   ├── verifiers.rs               # Pure-Rust RLVR verifiers (code_sandbox, tool_schema, json_schema, math, anti_loop)
│   ├── compare.rs                 # Paired task-clustered bootstrap 95% CI & exact two-sided sign test
│   ├── distiller.rs               # Reverse-chronological waking-log tool outcome linker + PII / #nolearn redaction
│   ├── self_distill.rs            # Local-model skill & hindsight distillation + deduplicated skill consolidation
│   ├── store.rs                   # Atomic versioned overlay store, 14-gen history, morning report & rollback
│   ├── scheduler.rs               # Idle guard, Windows Task Scheduler / Linux crontab, live `/v1/overlay/reload`
│   ├── chat_template.rs           # Model-native chat & tool-call tokenization
│   ├── http_client.rs             # Zero-heavy-dependency HTTP/JSON client
│   └── probe_loop.rs              # Anti-loop stress probe
├── tasks/                         # Bundled verifiable RLVR & held-out evaluation suites (JSONL)
├── examples/try_1night/           # Turnkey 1-command A/B starter kit (Windows & Linux)
└── docs/
    └── DESIGN.md                  # This document
```

---

## 3. Method-B Mathematical Pipeline (`dream_qwen4.rs` / `dream.rs`)

Tsuki's overnight update (`tsuki dream`) runs in **five deterministic phases** in a single streaming pass over the collected trajectories:

### Phase 0 — Canary Null-Space Basis (`U0`)
Runs a forward pass over a fixed general-knowledge canary set (`eval_gate` / canary prompts) and extracts a compact orthonormal activation subspace $U_0$ per target layer on GPU. Updates are projected orthogonally against protected canary directions so continual nights do not erode unrelated capabilities.

### Stage 1 — Null-Space Sketch (`Q_l`) & Top-64 Exact Output Pullback
- Builds an orthonormal per-target input sketch basis $Q_\ell \in \mathbb{R}^{d_{\text{in}} \times k}$ ($k = 64$) orthogonal to protected canary directions.
- Computes the exact policy-gradient / OPSD token-level output signal at the vocabulary head using sparse Top-64 logits and pulls it cleanly through `final_hc_mixer` (`pullback.rs`).
- For **RLVR**, advantages are Dr. GRPO group-centered ($a_i = r_i - \bar{r}_g$) with variance filtering (groups where all $G$ samples pass or all fail contribute zero noise) and automatic filtering of truncated (`finish_reason == "length"`) trajectories.

### Stage 2B — Chunk-Local Token-Local VJP & Closed-Form Woodbury Solve
Trajectories are streamed in fixed chunks of $C = 256$ tokens:
1. Forward activations for the current chunk are computed across all layers (`L0 → L39` on Qwen4, `L0 → L47` on Inkling-2-Mini).
2. Reverse token-local VJP runs from top to bottom (`L39 → L0`), **cutting $O(T^2)$ cross-token attention backward** while preserving exact local Jacobians through **Shared Experts**, **NVFP4 Top-8 MoE experts**, and **Hyper-Connections**.
3. For each dense target matrix $W_{\ell, m} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ (`80` dense targets across all 40 layers on Qwen4), Tsuki accumulates only fixed-size sufficient statistics in the $k = 64$ basis:
   $$G_{\ell, m} = \sum_{t=1}^{N} w_t\, x_t^{(Q)} {x_t^{(Q)}}^\top \in \mathbb{R}^{k \times k}, \qquad R_{\ell, m} = \sum_{t=1}^{N} a_t w_t\, \delta y_t\, {x_t^{(Q)}}^\top \in \mathbb{R}^{d_{\text{out}} \times k}$$
4. Each chunk's VJP scratch is immediately reused by the next chunk, keeping extra VRAM strictly independent of dataset token count $N$:
   $$\text{VRAM}_{\text{extra}} = \underbrace{\sum_{\ell, m} \left(k^2 + d_{\text{out}} k + d_{\text{in}} k\right) \cdot 4\text{ B}}_{\approx 54\text{ MiB across 80 Qwen4 targets}} + \underbrace{\mathcal{O}(C \cdot d_{\text{model}})}_{\approx 188\text{ MiB reusable chunk scratch}} \approx 242\text{–}274\text{ MiB}$$
5. After the single pass finishes, each target solves the ridge-regularized closed-form Woodbury system:
   $$C_{\ell, m}^\top = \left(G_{\ell, m} + \lambda I\right)^{-1} R_{\ell, m}^\top, \qquad \Delta W_{\ell, m} = C_{\ell, m} Q_{\ell, m}^\top$$
   followed by Eckart-Young SVD rank compression (default `rank = 20` per night; configurable stacking cap via `--max-stacked-rank`).

### Stage 3 & 4 — Symmetric Equal-KL Method X QP + Hard Canary KL Ray Line Search
- Groups all 40 layers into **8 symmetric depth blocks** (`B0_L0-4` … `B7_L35-39`) and allocates block gains via a symmetric Equal-KL quadratic program (**Method X QP**), letting high-SNR middle/deep spine layers receive budget naturally with zero artificial layer caps.
- Executes a **Hard Canary KL Ray Line Search** on the live forward pass (including a **Live-Route MoE Audit** so MoE router shifts are measured under actual discrete Top-8 routing, not just frozen routes) to choose the exact safe global step $\tau \in [0, 1]$ keeping canary `live_KL` strictly within tolerance.

### Stage 5 — Atomic Overlay Export & Zero-Downtime Hot-Reload
- Saves `{key}.lora_A` and `{key}.lora_B` in BF16 `.safetensors` (`~8.3 MiB` per night on Qwen4, `~6.6 MiB` on Inkling-2-Mini).
- SmallTide merges $W \leftarrow W + B A$ directly into dense weights on GPU at startup (`~5.6 s`) or via live `POST /v1/overlay/reload` (`~1.1 s`, zero downtime, **0% serving slowdown** regardless of rank).
- Versioned history (`overlays/YYYY-MM-DD_HHMMSS/`, 14-generation rotation) enables instant atomic `tsuki rollback`.

---

## 4. Supported Targets & Hardware Profiles

| Target Model | Architecture | Targets Updated | Extra Dream VRAM | Throughput (Stage 2B) |
| :--- | :--- | :--- | :---: | :---: |
| **Qwen4-35B-A3B-NVFP4** | 40L MoE + Shared Expert + Hyper-Connections | 80 dense targets (all 40L) | **`+242–274 MiB`** ($O(1)$) | `368–399 tok/s` (RTX PRO 6000) · `249 tok/s` (DGX Spark GB10) |
| **Inkling-2-Mini 30B** | 48 logical layers (looped MoE, NVFP4/MXFP8) | 40 dense + controller targets | **`+610 MiB`** ($O(1)$) | `~695 tok/s` (RTX PRO 6000) |

- **16 GB Consumer GPUs**: SmallTide's TideLM pager streams cold MoE experts from system RAM/NVMe while keeping dense weights (`~4.8 GiB` on Qwen4) and Tsuki's `+0.27 GiB` scratch resident in VRAM.
- **Workstation / Unified-Memory GPUs (RTX PRO 6000 96 GB, NVIDIA DGX Spark GB10 128 GB)**: All experts remain 100% resident in VRAM, and on 96 GB GPUs Tsuki can dream concurrently alongside a live serving instance.
- **Platforms**: Native builds verified on **Windows 11 (MSVC + CUDA)** and **Linux `x86_64` / `aarch64` (GCC + CUDA, including DGX Spark `sm_121`)**.

---

## 5. Verified Benchmark Summary

Full tables, confidence intervals, and plots live in [README.md](../README.md):

1. **Qwen4-35B-A3B 7-Night Continual RL + Unrelated Forgetting (`week7`, 104 unseen tasks + 100 MMLU-Pro non-STEM)**:
   - Highest-precision endpoint (`N0 vs N7`, `r=140`, `416` completions each): **`86.78% → 91.83%` (`+5.05 pts`, paired 95% CI `[+1.92%, +8.41%]`, `17W/4L`, perm `p = 0.0035`)**; Unseen Tool **`+11.46 pts` (`6W/0L`, `p = 0.033`)**.
   - All-nights pooled (`N1..N7`, `1,456` completions vs `N0 416`, zero post-hoc selection): **`+3.33 pts` (`95% CI [+0.48%, +6.35%]`, `p = 0.0308`)**.
   - Unrelated general knowledge (`MMLU-Pro 100`, `temp=0`, 8 non-STEM subjects): **`76/100 → 76/100`** (`94%` exact question-by-question agreement with base, `+3 / -3` symmetric flips).
   - Extra VRAM: **`+274.0 MiB`** identical across all 7 nights (`20K–82K` response tokens, rank `20 → 140`).
2. **Direct Head-to-Head vs. PyTorch LoRA Dr. GRPO (`Inkling-2-Mini 30B`, identical `198,487` tokens)**:
   - **`21.6×` less extra VRAM** (`+0.60 GiB` vs `+12.84 GiB`), **`23.7×` faster wall time** (`4.8 min` vs `112.6 min`), **`2.6×` smaller overlay**, and **`+3.12 pts` stronger held-out unseen generalization** (`58.59%` vs `55.47%`).

---

## 6. Known Limitations & Active Engineering Roadmap

1. **Weighted Multi-Month Compression**: Uncompressed rank stacking (`--max-stacked-rank 0`) preserved the full `+5.05 pts` gain at Night 7 (`r=140`, `58.1 MB`), while unweighted Frobenius SVD compression to `r=128` dipped `-2.16 pts` (`89.66%`). Implementing activation/Fisher-weighted SVD compression is the next priority for multi-month continual horizons (`rank > 500`).
2. **Lower-Baseline Continual-Climb Slope**: Because base Qwen4-35B-A3B already scored `91.88%` on Code (`BigCodeBench + MBPP`) in our first 7-night benchmark, gains plateaued after Night 2. A harder `~50%`-baseline 7-night continual-climb evaluation (LiveCodeBench Medium + Omni-MATH, with pre-registered task-clustered slope bootstrap) is actively running.
3. **Engine Portability**: Currently links directly to SmallTide's native Rust/CUDA engine for zero-overhead Method-B VJP and GPU hot-reload. Lightweight tap/overlay adapters for additional open inference runtimes are planned.
