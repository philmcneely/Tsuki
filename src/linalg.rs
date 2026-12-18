//! Fast pure-Rust linear algebra for Null-Space QR, Woodbury Cholesky, and Non-Negative QP.
//! Zero external BLAS dependencies; parallelized with `std::thread::scope`.

/// Simple deterministic xorshift64* + Box-Muller Gaussian PRNG.
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { seed },
        }
    }

    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.state;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.state = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    #[inline]
    pub fn next_f32_unit(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u.clamp(1e-7, 1.0 - 1e-7)
    }

    #[inline]
    pub fn next_normal(&mut self) -> f32 {
        let u1 = self.next_f32_unit();
        let u2 = self.next_f32_unit();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// Computes `C = A @ B` where `A` is `[m, k]` row-major and `B` is `[k, n]` row-major.
pub fn matmul_rm(a: &[f32], b: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];
    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
    if m < 32 || n_threads <= 1 {
        matmul_rm_range(a, b, &mut c, k, n);
        return c;
    }
    let chunk_rows = m.div_ceil(n_threads);
    std::thread::scope(|s| {
        for (ti, c_chunk) in c.chunks_mut(chunk_rows * n).enumerate() {
            let r0 = ti * chunk_rows;
            let r1 = (r0 + chunk_rows).min(m);
            let a_slice = &a[r0 * k..r1 * k];
            s.spawn(move || matmul_rm_range(a_slice, b, c_chunk, k, n));
        }
    });
    c
}

fn matmul_rm_range(a: &[f32], b: &[f32], c: &mut [f32], k: usize, n: usize) {
    let m = a.len() / k;
    for i in 0..m {
        let a_row = &a[i * k..(i + 1) * k];
        let c_row = &mut c[i * n..(i + 1) * n];
        for p in 0..k {
            let av = a_row[p];
            if av == 0.0 {
                continue;
            }
            let b_row = &b[p * n..(p + 1) * n];
            for j in 0..n {
                c_row[j] += av * b_row[j];
            }
        }
    }
}

/// Computes `C += A^T @ B` where `A` is `[m, k]` row-major, `B` is `[m, n]` row-major, `C` is `[k, n]`.
pub fn matmul_at_b_add(c: &mut [f32], a: &[f32], b: &[f32], m: usize, k: usize, n: usize) {
    let n_threads = std::thread::available_parallelism().map_or(1, |p| p.get()).min(16);
    if m < 64 || n_threads <= 1 {
        for i in 0..m {
            let ar = &a[i * k..(i + 1) * k];
            let br = &b[i * n..(i + 1) * n];
            for r in 0..k {
                let av = ar[r];
                if av == 0.0 {
                    continue;
                }
                let cr = &mut c[r * n..(r + 1) * n];
                for j in 0..n {
                    cr[j] += av * br[j];
                }
            }
        }
        return;
    }
    let chunk_rows = m.div_ceil(n_threads);
    let partials: Vec<Vec<f32>> = std::thread::scope(|s| {
        let mut handles = Vec::new();
        for ti in 0..n_threads {
            let r0 = ti * chunk_rows;
            if r0 >= m {
                break;
            }
            let r1 = (r0 + chunk_rows).min(m);
            let a_sl = &a[r0 * k..r1 * k];
            let b_sl = &b[r0 * n..r1 * n];
            handles.push(s.spawn(move || {
                let mut loc = vec![0.0f32; k * n];
                let rows = r1 - r0;
                for i in 0..rows {
                    let ar = &a_sl[i * k..(i + 1) * k];
                    let br = &b_sl[i * n..(i + 1) * n];
                    for r in 0..k {
                        let av = ar[r];
                        if av == 0.0 {
                            continue;
                        }
                        let cr = &mut loc[r * n..(r + 1) * n];
                        for j in 0..n {
                            cr[j] += av * br[j];
                        }
                    }
                }
                loc
            }));
        }
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for loc in partials {
        for (dst, src) in c.iter_mut().zip(loc.iter()) {
            *dst += *src;
        }
    }
}

/// Projects rows of `x [m, d]` orthogonally out of orthonormal columns `u0 [d, r0]`:
/// `x_out = x - (x @ u0) @ u0^T`.
pub fn project_nullspace(x: &[f32], u0: &[f32], m: usize, d: usize, r0: usize) -> Vec<f32> {
    if r0 == 0 {
        return x.to_vec();
    }
    let proj = matmul_rm(x, u0, m, d, r0); // [m, r0]
    // u0_t is [r0, d]
    let mut u0_t = vec![0.0f32; r0 * d];
    for i in 0..d {
        for j in 0..r0 {
            u0_t[j * d + i] = u0[i * r0 + j];
        }
    }
    let back = matmul_rm(&proj, &u0_t, m, r0, d);
    x.iter().zip(back.iter()).map(|(&a, &b)| a - b).collect()
}

/// Modified Gram-Schmidt reduced QR with two-pass re-orthogonalization.
/// Input `a` is `[m, k]` row-major (`m >= k`). Returns orthonormal `Q [m, k_actual]` row-major and `k_actual`.
pub fn qr_reduced(a: &[f32], m: usize, k: usize) -> (Vec<f32>, usize) {
    // Work in column-major for cache locality!
    let mut cols: Vec<Vec<f32>> = (0..k)
        .map(|j| (0..m).map(|i| a[i * k + j]).collect())
        .collect();
    let mut q_cols: Vec<Vec<f32>> = Vec::with_capacity(k);

    for col in cols.iter_mut() {
        // Two passes of MGS for machine-precision orthogonality
        for _pass in 0..2 {
            for q in &q_cols {
                let mut dot = 0.0f64;
                for i in 0..m {
                    dot += (col[i] as f64) * (q[i] as f64);
                }
                let d32 = dot as f32;
                for i in 0..m {
                    col[i] -= d32 * q[i];
                }
            }
        }
        let mut norm_sq = 0.0f64;
        for &v in col.iter() {
            norm_sq += (v as f64) * (v as f64);
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-7 {
            let inv = (1.0 / norm) as f32;
            for v in col.iter_mut() {
                *v *= inv;
            }
            q_cols.push(col.clone());
        }
    }
    let ka = q_cols.len();
    let mut out = vec![0.0f32; m * ka];
    for j in 0..ka {
        for i in 0..m {
            out[i * ka + j] = q_cols[j][i];
        }
    }
    (out, ka)
}

/// Solves SPD linear system `G @ X = B` in f64 Cholesky, where `G` is `[k, k]`, `B` is `[k, n]`.
/// Returns `X` `[k, n]` row-major f32.
pub fn cholesky_solve(g: &[f32], b: &[f32], k: usize, n: usize) -> Vec<f32> {
    let mut l = vec![0.0f64; k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = g[i * k + j] as f64;
            for p in 0..j {
                sum -= l[i * k + p] * l[j * k + p];
            }
            if i == j {
                l[i * k + j] = sum.max(1e-12).sqrt();
            } else {
                l[i * k + j] = sum / l[j * k + j];
            }
        }
    }

    let mut x = vec![0.0f32; k * n];
    let mut y = vec![0.0f64; k];
    let mut col_x = vec![0.0f64; k];
    for col in 0..n {
        // Forward substitution: L y = b[:, col]
        for i in 0..k {
            let mut sum = b[i * n + col] as f64;
            for p in 0..i {
                sum -= l[i * k + p] * y[p];
            }
            y[i] = sum / l[i * k + i];
        }
        // Backward substitution: L^T x = y
        for i in (0..k).rev() {
            let mut sum = y[i];
            for p in (i + 1)..k {
                sum -= l[p * k + i] * col_x[p];
            }
            col_x[i] = sum / l[i * k + i];
            x[i * n + col] = col_x[i] as f32;
        }
    }
    x
}

/// Exact projected gradient solver for `min_{g >= 0} 0.5 g^T H g - rhs^T g` on small `M x M` SPD matrix.
pub fn solve_nnqp(h_mat: &[f64], rhs: &[f64], m: usize, steps: usize) -> Vec<f64> {
    // Power iteration for largest eigenvalue L of H
    let mut v = vec![1.0f64 / (m as f64).sqrt(); m];
    let mut eig = 1.0f64;
    for _ in 0..30 {
        let mut hv = vec![0.0f64; m];
        for i in 0..m {
            for j in 0..m {
                hv[i] += h_mat[i * m + j] * v[j];
            }
        }
        let nrm = hv.iter().map(|x| x * x).sum::<f64>().sqrt().max(1e-12);
        eig = nrm;
        for i in 0..m {
            v[i] = hv[i] / nrm;
        }
    }
    let lr = 1.0 / eig.max(1e-9);
    let mut g = vec![0.0f64; m];
    for _ in 0..steps {
        let mut grad = vec![0.0f64; m];
        for i in 0..m {
            let mut s = -rhs[i];
            for j in 0..m {
                s += h_mat[i * m + j] * g[j];
            }
            grad[i] = s;
        }
        for i in 0..m {
            g[i] = (g[i] - lr * grad[i]).max(0.0);
        }
    }
    g
}

/// Frobenius norm of an f32 slice.
pub fn l2_norm(v: &[f32]) -> f32 {
    let s: f64 = v.iter().map(|&x| (x as f64) * (x as f64)).sum();
    s.sqrt() as f32
}

/// Exact top-`r` Eckart-Young compression of a `k x out_f` Woodbury solution `c_t` (within orthonormal
/// input subspace `q [in_f, k]`) down to rank `r` (`r <= k`):
///   `c_t^T @ q^T  ≈  B [out_f, r] @ A [r, in_f]`
/// Preserves exact row-orthonormality of `A` AND exact Canary null-space orthogonality `A @ U0 = 0`!
/// Uses exact cyclic Jacobi eigendecomposition on the small `k x k` symmetric PSD Gram matrix `M = c_t @ c_t^T`.
pub fn svd_compress_woodbury(
    q: &[f32],    // [in_f, k]
    c_t: &[f32],  // [k, out_f]
    in_f: usize,
    out_f: usize,
    k: usize,
    rank: usize,
) -> (Vec<f32>, Vec<f32>, usize) {
    let r_out = rank.min(k);
    if k <= r_out {
        let mut b = vec![0.0f32; out_f * k];
        for r in 0..out_f {
            for j in 0..k {
                b[r * k + j] = c_t[j * out_f + r];
            }
        }
        let mut a = vec![0.0f32; k * in_f];
        for j in 0..k {
            for c in 0..in_f {
                a[j * in_f + c] = q[c * k + j];
            }
        }
        return (a, b, k);
    }

    // 1. Form symmetric PSD Gram matrix M = c_t @ c_t^T [k, k] in f64
    let mut m = vec![0.0f64; k * k];
    for i in 0..k {
        let ri = &c_t[i * out_f..(i + 1) * out_f];
        for j in 0..=i {
            let rj = &c_t[j * out_f..(j + 1) * out_f];
            let mut dot = 0.0f64;
            for d in 0..out_f {
                dot += (ri[d] as f64) * (rj[d] as f64);
            }
            m[i * k + j] = dot;
            m[j * k + i] = dot;
        }
    }

    // 2. Exact cyclic Jacobi eigendecomposition: M = V diag(evals) V^T (V stored row-major [k, k], columns = eigenvectors)
    let mut v = vec![0.0f64; k * k];
    for i in 0..k {
        v[i * k + i] = 1.0;
    }
    for _sweep in 0..40 {
        let mut max_off = 0.0f64;
        for p in 0..k {
            for q_i in (p + 1)..k {
                let apq = m[p * k + q_i];
                let abs_apq = apq.abs();
                if abs_apq > max_off {
                    max_off = abs_apq;
                }
                if abs_apq < 1e-14 {
                    continue;
                }
                let app = m[p * k + p];
                let aqq = m[q_i * k + q_i];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                m[p * k + p] = app - t * apq;
                m[q_i * k + q_i] = aqq + t * apq;
                m[p * k + q_i] = 0.0;
                m[q_i * k + p] = 0.0;

                for i in 0..k {
                    if i != p && i != q_i {
                        let aip = m[i * k + p];
                        let aiq = m[i * k + q_i];
                        let nip = c * aip - s * aiq;
                        let niq = s * aip + c * aiq;
                        m[i * k + p] = nip;
                        m[p * k + i] = nip;
                        m[i * k + q_i] = niq;
                        m[q_i * k + i] = niq;
                    }
                    let vip = v[i * k + p];
                    let viq = v[i * k + q_i];
                    v[i * k + p] = c * vip - s * viq;
                    v[i * k + q_i] = s * vip + c * viq;
                }
            }
        }
        if max_off < 1e-12 {
            break;
        }
    }

    // 3. Sort eigenpairs by descending eigenvalue and select top r_out
    let mut order: Vec<usize> = (0..k).collect();
    order.sort_by(|&a_i, &b_i| m[b_i * k + b_i].total_cmp(&m[a_i * k + a_i]));
    order.truncate(r_out);

    // U_r [k, r_out]: column j is eigenvector order[j]
    // A [r_out, in_f] = U_r^T @ Q^T -> A[j, c] = sum_p U_r[p, j] * Q[c, p]
    let mut a = vec![0.0f32; r_out * in_f];
    for (j, &col) in order.iter().enumerate() {
        let u_col: Vec<f64> = (0..k).map(|p| v[p * k + col]).collect();
        for c in 0..in_f {
            let q_row = &q[c * k..(c + 1) * k];
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += u_col[p] * (q_row[p] as f64);
            }
            a[j * in_f + c] = acc as f32;
        }
    }

    // B [out_f, r_out] = c_t^T @ U_r -> B[r, j] = sum_p c_t[p, r] * U_r[p, j]
    let mut b = vec![0.0f32; out_f * r_out];
    for (j, &col) in order.iter().enumerate() {
        let u_col: Vec<f64> = (0..k).map(|p| v[p * k + col]).collect();
        for r in 0..out_f {
            let mut acc = 0.0f64;
            for p in 0..k {
                acc += (c_t[p * out_f + r] as f64) * u_col[p];
            }
            b[r * r_out + j] = acc as f32;
        }
    }

    (a, b, r_out)
}

/// Inverse of a symmetric positive-definite matrix `a` (`[n, n]` row-major, f32 in / f32 out) via an
/// f64 Cholesky factorization; the `n` triangular solves run on `threads` threads.
/// Used once per QSA layer by `--attn-value-targets` for `(Wo Wo^T + lambda I)^-1` (`n = 2048`).
pub fn spd_inverse(a: &[f32], n: usize, threads: usize) -> Vec<f32> {
    // L (row-major lower) with A = L L^T
    let mut l = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            let (li, lj) = (&l[i * n..i * n + j], &l[j * n..j * n + j]);
            let mut sum = a[i * n + j] as f64;
            for p in 0..j {
                sum -= li[p] * lj[p];
            }
            l[i * n + j] = if i == j { sum.max(1e-30).sqrt() } else { sum / l[j * n + j] };
        }
    }
    // U = L^T row-major so the back substitution also walks contiguous rows.
    let mut u = vec![0.0f64; n * n];
    for i in 0..n {
        for j in 0..=i {
            u[j * n + i] = l[i * n + j];
        }
    }
    let mut inv = vec![0.0f32; n * n];
    let threads = threads.clamp(1, n.max(1));
    let cols_per = n.div_ceil(threads).max(1);
    let (l_ref, u_ref) = (&l, &u);
    std::thread::scope(|scope| {
        // Each thread owns a block of columns of the inverse, written as rows (the inverse is symmetric).
        for (ti, blk) in inv.chunks_mut(cols_per * n).enumerate() {
            scope.spawn(move || {
                let mut y = vec![0.0f64; n];
                for (ci, out_row) in blk.chunks_mut(n).enumerate() {
                    let col = ti * cols_per + ci;
                    // Forward: L y = e_col (y[..col] = 0)
                    for i in 0..n {
                        if i < col {
                            y[i] = 0.0;
                            continue;
                        }
                        let li = &l_ref[i * n + col..i * n + i];
                        let mut sum = if i == col { 1.0 } else { 0.0 };
                        for (p, lv) in li.iter().enumerate() {
                            sum -= lv * y[col + p];
                        }
                        y[i] = sum / l_ref[i * n + i];
                    }
                    // Backward: U x = y
                    for i in (0..n).rev() {
                        let ui = &u_ref[i * n + i + 1..(i + 1) * n];
                        let mut sum = y[i];
                        for (p, uv) in ui.iter().enumerate() {
                            sum -= uv * y[i + 1 + p];
                        }
                        y[i] = sum / u_ref[i * n + i];
                    }
                    for i in 0..n {
                        out_row[i] = y[i] as f32;
                    }
                }
            });
        }
    });
    inv
}

/// Top input directions of a low-rank delta `ΔW = B·A` (`a` is `[rk, in_f]`, `b` is `[out_f, rk]`,
/// both row-major): its leading right singular vectors, as `[in_f, k]` row-major with orthonormal
/// columns, the share of `‖ΔW‖²` they carry, and each column's `σ²`. At most `n_keep` columns.
pub fn lowrank_top_inputs(
    a: &[f32],
    b: &[f32],
    rk: usize,
    in_f: usize,
    out_f: usize,
    n_keep: usize,
) -> (Vec<f32>, usize, f64, Vec<f64>) {
    if rk == 0 || n_keep == 0 {
        return (Vec::new(), 0, 0.0, Vec::new());
    }
    let mut at = vec![0.0f32; in_f * rk];
    for k in 0..rk {
        for i in 0..in_f {
            at[i * rk + k] = a[k * in_f + i];
        }
    }
    let (qa, ka) = qr_reduced(&at, in_f, rk); // [in_f, ka]
    if ka == 0 {
        return (Vec::new(), 0, 0.0, Vec::new());
    }
    // C = B · (A · Qa)  -> [out_f, ka]; ΔW = C · Qaᵀ
    let aq = matmul_rm(a, &qa, rk, in_f, ka);
    let c = matmul_rm(b, &aq, out_f, rk, ka);
    let mut g = vec![0.0f64; ka * ka];
    for r in 0..out_f {
        let row = &c[r * ka..(r + 1) * ka];
        for i in 0..ka {
            let ci = row[i] as f64;
            for j in i..ka {
                g[i * ka + j] += ci * row[j] as f64;
            }
        }
    }
    for i in 0..ka {
        for j in 0..i {
            g[i * ka + j] = g[j * ka + i];
        }
    }
    let (vals, vecs) = jacobi_eigh(&mut g, ka);
    let total: f64 = vals.iter().map(|v| v.max(0.0)).sum();
    let mut order: Vec<usize> = (0..ka).collect();
    order.sort_by(|&x, &y| vals[y].total_cmp(&vals[x]));
    let vmax = vals[order[0]].max(0.0);
    let keep: Vec<usize> = order.into_iter().take(n_keep).filter(|&j| vals[j] > vmax * 1e-10).collect();
    let k = keep.len();
    let kept: f64 = keep.iter().map(|&j| vals[j].max(0.0)).sum();
    let mut out = vec![0.0f32; in_f * k];
    for i in 0..in_f {
        for (c_i, &j) in keep.iter().enumerate() {
            let mut s = 0.0f64;
            for m in 0..ka {
                s += qa[i * ka + m] as f64 * vecs[m * ka + j];
            }
            out[i * k + c_i] = s as f32;
        }
    }
    let sig2: Vec<f64> = keep.iter().map(|&j| vals[j].max(0.0)).collect();
    (out, k, if total > 0.0 { kept / total } else { 0.0 }, sig2)
}

/// Cyclic Jacobi eigen-decomposition of a symmetric `[n, n]` row-major matrix (destroyed).
/// Returns eigenvalues and eigenvectors (`vecs[:, j]` row-major, column `j` belongs to value `j`).
pub fn jacobi_eigh(a: &mut [f64], n: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0f64; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    for _sweep in 0..60 {
        let mut off = 0.0f64;
        let mut diag = 0.0f64;
        for i in 0..n {
            diag += a[i * n + i] * a[i * n + i];
            for j in i + 1..n {
                off += a[i * n + j] * a[i * n + j];
            }
        }
        if off <= 1e-24 * diag.max(1e-300) {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let t = if theta == 0.0 { 1.0 } else { t };
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let akp = a[k * n + p];
                    let akq = a[k * n + q];
                    a[k * n + p] = c * akp - s * akq;
                    a[k * n + q] = s * akp + c * akq;
                }
                for k in 0..n {
                    let apk = a[p * n + k];
                    let aqk = a[q * n + k];
                    a[p * n + k] = c * apk - s * aqk;
                    a[q * n + k] = s * apk + c * aqk;
                }
                for k in 0..n {
                    let vkp = v[k * n + p];
                    let vkq = v[k * n + q];
                    v[k * n + p] = c * vkp - s * vkq;
                    v[k * n + q] = s * vkp + c * vkq;
                }
            }
        }
    }
    ((0..n).map(|i| a[i * n + i]).collect(), v)
}
