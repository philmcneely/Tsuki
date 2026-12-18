//! Pure-Rust BF16 `.safetensors` writer and in-place BF16/F32 LoRA application
//! 100% compatible with SmallTide's `DenseOverlay` (`SMALLTIDE_OVERLAY`).

use crate::linalg::{matmul_rm, qr_reduced, svd_compress_woodbury};
use smalltide_io::quant::{bf16_to_f32, f32_to_bf16};
use smalltide_io::safetensors::inspect_safetensors_header;
use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::Path;

/// A single low-rank LoRA candidate `Delta_W = B @ A` where `A: [rank, in_f]`, `B: [out_f, rank]`.
#[derive(Debug, Clone)]
pub struct LowRankAdapter {
    pub key: String, // e.g. "model.llm.layers.18.attn.wo_ud.weight"
    pub layer_idx: usize,
    #[allow(dead_code)]
    pub role: TargetRole,
    pub out_f: usize,
    pub in_f: usize,
    pub rank: usize,
    pub a: Vec<f32>, // [rank, in_f] row-major (orthonormal rows Q^T!)
    pub b: Vec<f32>, // [out_f, rank] row-major (unit-normalized so ||B||_F == 0.01 * ||W||_F)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TargetRole {
    WoUd,
    GateAttn,
    Router,
    /// Inkling-2-Mini Loop Core MLP controller projections (`controllers.mlp.{down,gain,forget}_weight`).
    CtrlMlpDown,
    CtrlMlpGain,
    CtrlMlpForget,
    Qwen4AttnOut,
    Qwen4SharedDown,
    /// Experimental (`--attn-value-targets`): `self_attn.v_proj` of a Qwen4 QSA layer.
    Qwen4AttnValue,
    /// Experimental (`--attn-gate-targets` / `--attn-query-targets`): `linear_attn.in_proj_z` of a GDN layer,
    /// `self_attn.q_proj` (query + gate halves) of a QSA layer.
    Qwen4AttnPre,
    /// Inkling-2-Mini `attn.wq_du` (raw query projection).
    QueryUd,
}

/// Applies `base_bf16 + scale * (B @ A)` returning a fresh BF16 byte buffer `[out_f * in_f * 2]`.
pub fn apply_lowrank_to_bf16(
    base_bf16: &[u8],
    ad: &LowRankAdapter,
    scale: f32,
) -> Vec<u8> {
    let mut out = base_bf16.to_vec();
    if scale == 0.0 || ad.rank == 0 {
        return out;
    }
    let (nr, kc, rk) = (ad.out_f, ad.in_f, ad.rank);
    let mut row_delta = vec![0.0f32; kc];
    for r in 0..nr {
        row_delta.fill(0.0);
        let b_row = &ad.b[r * rk..(r + 1) * rk];
        for k in 0..rk {
            let bv = b_row[k] * scale;
            if bv == 0.0 {
                continue;
            }
            let a_row = &ad.a[k * kc..(k + 1) * kc];
            for c in 0..kc {
                row_delta[c] += bv * a_row[c];
            }
        }
        let off = r * kc * 2;
        for c in 0..kc {
            let idx = off + c * 2;
            let w = bf16_to_f32(u16::from_le_bytes([out[idx], out[idx + 1]]));
            let b = f32_to_bf16(w + row_delta[c]).to_le_bytes();
            out[idx] = b[0];
            out[idx + 1] = b[1];
        }
    }
    out
}

/// Applies `base_f32 + scale * (B @ A)` returning a fresh F32 buffer `[out_f * in_f]`.
pub fn apply_lowrank_to_f32(
    base_f32: &[f32],
    ad: &LowRankAdapter,
    scale: f32,
) -> Vec<f32> {
    let mut out = base_f32.to_vec();
    if scale == 0.0 || ad.rank == 0 {
        return out;
    }
    let (nr, kc, rk) = (ad.out_f, ad.in_f, ad.rank);
    for r in 0..nr {
        let b_row = &ad.b[r * rk..(r + 1) * rk];
        let d_row = &mut out[r * kc..(r + 1) * kc];
        for k in 0..rk {
            let bv = b_row[k] * scale;
            if bv == 0.0 {
                continue;
            }
            let a_row = &ad.a[k * kc..(k + 1) * kc];
            for c in 0..kc {
                d_row[c] += bv * a_row[c];
            }
        }
    }
    out
}

/// Writes BF16 LoRA adapters to a standard `.safetensors` file readable by SmallTide's `DenseOverlay`.
pub fn save_overlay_safetensors(
    path: &Path,
    adapters: &[LowRankAdapter],
    scales: &[f32],
    metadata: &BTreeMap<String, String>,
) -> std::io::Result<usize> {
    if let Some(p) = path.parent() {
        std::fs::create_dir_all(p)?;
    }

    let mut data_buf: Vec<u8> = Vec::new();
    let mut header_map = serde_json::Map::new();
    if !metadata.is_empty() {
        let mut meta_obj = serde_json::Map::new();
        for (k, v) in metadata {
            meta_obj.insert(k.clone(), serde_json::Value::String(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), serde_json::Value::Object(meta_obj));
    }

    let mut push_bf16 = |name: String, shape: Vec<usize>, vals: &[f32], scale: f32| {
        let start = data_buf.len();
        for &v in vals {
            let bits = f32_to_bf16(v * scale).to_le_bytes();
            data_buf.extend_from_slice(&bits);
        }
        let end = data_buf.len();
        let entry = serde_json::json!({
            "dtype": "BF16",
            "shape": shape,
            "data_offsets": [start, end],
        });
        header_map.insert(name, entry);
    };

    for (ad, &sc) in adapters.iter().zip(scales.iter()) {
        push_bf16(format!("{}.lora_A", ad.key), vec![ad.rank, ad.in_f], &ad.a, 1.0);
        push_bf16(format!("{}.lora_B", ad.key), vec![ad.out_f, ad.rank], &ad.b, sc);
    }

    let mut hdr_bytes = serde_json::to_vec(&serde_json::Value::Object(header_map)).unwrap();
    // Pad JSON header with spaces to 8-byte alignment (clean safetensors convention)
    while hdr_bytes.len() % 8 != 0 {
        hdr_bytes.push(b' ');
    }

    let mut f = File::create(path)?;
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
    f.write_all(&hdr_bytes)?;
    f.write_all(&data_buf)?;
    f.flush()?;
    Ok(8 + hdr_bytes.len() + data_buf.len())
}

/// Loads an existing SmallTide BF16 LoRA overlay `.safetensors` into a map `weight_key -> (rank, in_f, out_f, A, B)`
/// so multi-night continual dreaming can stack fresh rank-r updates cleanly (`rank_total = rank_prev + rank_new`).
pub fn load_overlay_safetensors(
    path: &Path,
) -> std::io::Result<HashMap<String, (usize, usize, usize, Vec<f32>, Vec<f32>)>> {
    let hdr = inspect_safetensors_header(path)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, format!("{e}")))?;
    let data_base = 8u64 + hdr.header_len;
    let mut f = File::open(path)?;

    let read_f32 = |f: &mut File, offsets: [usize; 2], dtype: &str| -> std::io::Result<Vec<f32>> {
        let len = offsets[1] - offsets[0];
        f.seek(SeekFrom::Start(data_base + offsets[0] as u64))?;
        let mut raw = vec![0u8; len];
        f.read_exact(&mut raw)?;
        if dtype == "F32" {
            Ok(raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        } else {
            Ok(raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect())
        }
    };

    let mut out = HashMap::new();
    for (k, entry_a) in &hdr.tensors {
        let Some(base_key) = k.strip_suffix(".lora_A") else {
            continue;
        };
        let b_key = format!("{base_key}.lora_B");
        let Some(entry_b) = hdr.tensors.get(&b_key) else {
            continue;
        };
        if entry_a.shape.len() != 2 || entry_b.shape.len() != 2 {
            continue;
        }
        let rank = entry_a.shape[0];
        let in_f = entry_a.shape[1];
        let out_f = entry_b.shape[0];
        let a = read_f32(&mut f, entry_a.data_offsets, &entry_a.dtype)?;
        let b = read_f32(&mut f, entry_b.data_offsets, &entry_b.dtype)?;
        out.insert(base_key.to_string(), (rank, in_f, out_f, a, b));
    }
    Ok(out)
}

/// Default cumulative LoRA rank cap across multi-night stacking (`rank <= 128` => `<= ~64 MB`).
/// Configurable via `--max-stacked-rank <N>` (`0` = uncapped).
pub const DEFAULT_MAX_STACKED_RANK: usize = 128;

/// Exact Eckart-Young rank compression of `B @ A` (`B: [out_f, r_tot]`, `A: [r_tot, in_f]`) down to `max_rank`:
///   1. Reduced QR of `A^T [in_f, r_tot] = Q [in_f, k] @ R_A [k, r_tot]`
///   2. Exact factor `C^T = R_A @ B^T [k, out_f]` so `B @ A == (C^T)^T @ Q^T`
///   3. Exact Jacobi SVD via `svd_compress_woodbury` keeping top `max_rank` singular values.
fn compress_lora_rank(
    a_cat: &[f32],
    b_cat: &[f32],
    in_f: usize,
    out_f: usize,
    r_tot: usize,
    max_rank: usize,
) -> (Vec<f32>, Vec<f32>, usize) {
    if r_tot <= max_rank {
        return (a_cat.to_vec(), b_cat.to_vec(), r_tot);
    }
    // 1. A_t [in_f, r_tot]
    let mut a_t = vec![0.0f32; in_f * r_tot];
    for r in 0..r_tot {
        for c in 0..in_f {
            a_t[c * r_tot + r] = a_cat[r * in_f + c];
        }
    }
    let (q, k_act) = qr_reduced(&a_t, in_f, r_tot);
    if k_act == 0 {
        return (vec![0.0f32; in_f], vec![0.0f32; out_f], 1);
    }
    // 2. R_A [k_act, r_tot] = Q^T [k_act, in_f] @ A_t [in_f, r_tot]
    let mut q_t = vec![0.0f32; k_act * in_f];
    for c in 0..in_f {
        for j in 0..k_act {
            q_t[j * in_f + c] = q[c * k_act + j];
        }
    }
    let r_a = matmul_rm(&q_t, &a_t, k_act, in_f, r_tot);
    // B_t [r_tot, out_f]
    let mut b_t = vec![0.0f32; r_tot * out_f];
    for o in 0..out_f {
        for r in 0..r_tot {
            b_t[r * out_f + o] = b_cat[o * r_tot + r];
        }
    }
    // C_t [k_act, out_f] = R_A @ B_t
    let c_t = matmul_rm(&r_a, &b_t, k_act, r_tot, out_f);
    // 3. Exact Eckart-Young SVD compression -> (A_new [r_out, in_f], B_new [out_f, r_out], r_out)
    svd_compress_woodbury(&q, &c_t, in_f, out_f, k_act, max_rank)
}

/// Stacks a previous night's `(A_prev, B_prev)` with a new night's `(A_new, sc_new * B_new)`
/// into one cumulative LoRA adapter, applying exact Eckart-Young SVD compression whenever
/// `rank_prev + rank_new > max_stacked_rank` (`0` = uncapped).
pub fn stack_with_prev_overlay(
    prev: &HashMap<String, (usize, usize, usize, Vec<f32>, Vec<f32>)>,
    adapters: &[LowRankAdapter],
    scales: &[f32],
    max_stacked_rank: usize,
) -> (Vec<LowRankAdapter>, Vec<f32>) {
    let rank_cap = if max_stacked_rank == 0 { usize::MAX } else { max_stacked_rank };
    let mut out_adapters = Vec::new();
    let mut out_scales = Vec::new();
    let mut seen = std::collections::HashSet::new();

    for (ad, &sc) in adapters.iter().zip(scales.iter()) {
        seen.insert(ad.key.clone());
        let has_new = sc.abs() >= 1e-4;
        if let Some((rp, in_p, out_p, a_p, b_p)) = prev.get(&ad.key) {
            if !has_new {
                let (a_c, b_c, r_c) = compress_lora_rank(a_p, b_p, *in_p, *out_p, *rp, rank_cap);
                out_adapters.push(LowRankAdapter {
                    key: ad.key.clone(),
                    layer_idx: ad.layer_idx,
                    role: ad.role,
                    out_f: *out_p,
                    in_f: *in_p,
                    rank: r_c,
                    a: a_c,
                    b: b_c,
                });
                out_scales.push(1.0);
            } else {
                let r_tot = *rp + ad.rank;
                // A_cat [r_tot, in_f]: stack rows of A_prev then A_new
                let mut a_cat = Vec::with_capacity(r_tot * ad.in_f);
                a_cat.extend_from_slice(a_p);
                a_cat.extend_from_slice(&ad.a);
                // B_cat [out_f, r_tot]: per row, concat B_prev[row] then sc * B_new[row]
                let mut b_cat = Vec::with_capacity(ad.out_f * r_tot);
                for r in 0..ad.out_f {
                    b_cat.extend_from_slice(&b_p[r * *rp..(r + 1) * *rp]);
                    for j in 0..ad.rank {
                        b_cat.push(ad.b[r * ad.rank + j] * sc);
                    }
                }
                let (a_c, b_c, r_c) =
                    compress_lora_rank(&a_cat, &b_cat, ad.in_f, ad.out_f, r_tot, rank_cap);
                out_adapters.push(LowRankAdapter {
                    key: ad.key.clone(),
                    layer_idx: ad.layer_idx,
                    role: ad.role,
                    out_f: ad.out_f,
                    in_f: ad.in_f,
                    rank: r_c,
                    a: a_c,
                    b: b_c,
                });
                out_scales.push(1.0);
            }
        } else if has_new {
            out_adapters.push(ad.clone());
            out_scales.push(sc);
        }
    }

    // Preserve any keys from prev that weren't in the current night's target set
    for (k, (rp, in_p, out_p, a_p, b_p)) in prev {
        if seen.contains(k) {
            continue;
        }
        out_adapters.push(LowRankAdapter {
            key: k.clone(),
            layer_idx: 0,
            role: TargetRole::WoUd,
            out_f: *out_p,
            in_f: *in_p,
            rank: *rp,
            a: a_p.clone(),
            b: b_p.clone(),
        });
        out_scales.push(1.0);
    }
    (out_adapters, out_scales)
}
