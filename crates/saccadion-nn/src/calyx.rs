//! Saccadion 13 "One Calyx" (`SACCALY1`): a single incremental evaluator for EVERY search node.
//!
//! One net, one answer per position. The previous engine evaluated ~95% of the tree with the Giant
//! Fiber reflex and blended three other evaluators along the PV. This module replaces all of that
//! with the full calyx used everywhere, affordable at every node because it is incremental and
//! because the whole network up to the 3-unit value head is exact integer arithmetic:
//!
//! ```text
//!   HalfKA rows (INT8) --sum--> INT16 accumulator [N] per hemisphere        (push_move / refresh)
//!   APL gate:      d = acc - thr ;  o = floor(beta * sum(max(acc, 0)) * 256 / N)
//!                  active <=> (d << 8) > o ;  a_q = LUT[(d << 8) - o]  in 1..=127
//!                  act = 127 * clamp(scale * e / 256, 0, 1)^2 (grid: a_q = round(act))
//!   MBON readout:  INT32 sum(a_q * w8) over the active Kenyon cells of the own hemisphere
//!   push-pull (E | I) SCReLU -> h_q = round(127 * h) -> bilateral convergence [2M -> H]
//!                  (INT8 weights, exact) -> SCReLU -> WDL logits
//!   (+ low-rank from/to policy readout: z = Wp_z * h_q, exact, then square tables)
//! ```
//!
//! The weights are quantized exactly as the QAT phase of `training/saccadion_tpu/calyx13.py`
//! produces them, so the JAX trainer and this code evaluate the same function. The file layout is
//! documented on [`CalyxNet::to_bytes`].
//!
//! Biological reading, kept only where it is also computationally right: Kenyon cells expand the
//! antennal (piece-square) input sparsely; the APL lateral inhibition sets that sparsity from the
//! population's own activity; each hemisphere's MBONs read their own KCs (ipsilateral); the two
//! hemispheres converge downstream, in the SMP-like second layer.

use saccadion_chess::features::{extract_lc4_looming_12, halfka_feature_index, king_bucket, HALFKA_DIM, LC4_LOOMING_DIM};
use saccadion_chess::position::Position;
use saccadion_chess::types::{Color, Move, MoveFlags, Piece, Square};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::OnceLock;

pub const CALYX_MAGIC: [u8; 8] = *b"SACCALY1";
pub const CALYX_FORMAT: u32 = 1;
/// Saccadion 15 Neurosurgeon Edition: Pairwise Dendritic Coincidence + LC4 Looming Threat Synapse.
pub const CALYX_FORMAT_V2: u32 = 2;
/// Logical `.saccnet` version reported by `SaccadionWeights` for a One-Calyx net.
pub const CALYX_SACCNET_VERSION: u32 = 11;
pub const CALYX_MAX_STACKS: usize = 8;
pub const CALYX_MAX_PLY: usize = 132;
/// Policy square tables: piece type x 64 squares, in the mover's king-bucket frame.
pub const POLICY_SQ_TABLE: usize = 6 * 64;
/// Grid of every activation between the sparse layers (`h_q = round(127 * h)`).
pub const ACT_GRID: f32 = 127.0;
/// Largest supported APL lookup table (the feature scale must be at least 1/256).
const ACT_LUT_MAX: usize = 1 << 16;
pub const CALYX_MAX_M2: usize = 256;
pub const CALYX_MAX_H: usize = 256;
pub const CALYX_MAX_R: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CalyxConfig {
    /// Kenyon cells per hemisphere (accumulator width `N`).
    pub acc_dim: usize,
    /// MBON units per hemisphere (`M`, half excitatory, half inhibitory).
    pub mbon_dim: usize,
    /// Bilateral convergence width (`H`).
    pub h2_dim: usize,
    /// Phase experts ("calyx compartments"), selected by `Position::calyx_regime_bucket`.
    pub stacks: usize,
    /// Policy latent rank (`R`); 0 disables the policy head.
    pub policy_rank: usize,
}

impl CalyxConfig {
    pub const PRO: CalyxConfig = CalyxConfig {
        acc_dim: 1024,
        mbon_dim: 64,
        h2_dim: 64,
        stacks: 8,
        policy_rank: 32,
    };
    /// Saccadion 16 APEX30M (~27.8M params): Stockfish-17/18 scale capacity with APL ~8% sparsity!
    pub const APEX30M: CalyxConfig = CalyxConfig {
        acc_dim: 2048,
        mbon_dim: 128,
        h2_dim: 128,
        stacks: 8,
        policy_rank: 48,
    };
    pub const TINY: CalyxConfig = CalyxConfig {
        acc_dim: 64,
        mbon_dim: 32,
        h2_dim: 32,
        stacks: 8,
        policy_rank: 8,
    };

    fn check(&self) -> std::io::Result<()> {
        let ok = self.acc_dim > 0
            && self.acc_dim % 32 == 0
            && self.acc_dim <= 4096
            && self.mbon_dim > 0
            && self.mbon_dim % 32 == 0
            && 2 * self.mbon_dim <= CALYX_MAX_M2
            && self.h2_dim > 0
            && self.h2_dim <= CALYX_MAX_H
            && (1..=CALYX_MAX_STACKS).contains(&self.stacks)
            && self.policy_rank <= CALYX_MAX_R;
        if ok {
            Ok(())
        } else {
            Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                format!("invalid Calyx config {self:?}"),
            ))
        }
    }
}

/// `act_lut[e] = round(127 * clamp(scale * e / 256, 0, 1)^2)`: the activation grid (0..=127).
fn build_act_lut(scale: f32) -> Vec<u8> {
    let e_max = (256.0 / scale).floor() as usize;
    (0..=e_max)
        .map(|e| {
            let c = (scale * e as f32 / 256.0).clamp(0.0, 1.0);
            (c * c * ACT_GRID + 0.5).floor().clamp(0.0, 127.0) as u8
        })
        .collect()
}

/// Quantized One-Calyx network. Per-stack tensors are stacked along their leading axis.
#[derive(Clone, Debug, PartialEq)]
pub struct CalyxNet {
    pub cfg: CalyxConfig,
    /// Binary format version (`1` = v13 One-Calyx, `2` = v15 Pairwise Coincidence + LC4 Threat Synapse).
    pub format: u32,
    /// `[HALFKA_DIM * N]` INT8 feature rows (row-major: feature, then accumulator dim).
    pub ft_q: Vec<i8>,
    /// Single dequantization scale of the feature table (`x = acc * scale`).
    pub ft_scale: f32,
    /// APL thresholds `[N]` on the accumulator grid (the gate is `acc - thr > o >> 8`).
    pub thr_q: Vec<i16>,
    /// APL global-inhibition gain per perspective (White = 0, Black = 1).
    pub apl_beta: [f32; 2],
    /// `[S * N * M]` MBON weights: one INT8 row per Kenyon cell.
    pub mbon_q: Vec<i8>,
    /// `[S * M]` MBON dequantization scales and biases (`pre = acc * scale + bias`).
    pub mbon_scale: Vec<f32>,
    pub mbon_bias: Vec<f32>,
    /// Convergence layer `[S * H * 2M]` INT8 with per-output scales `[S * H]` and biases `[S * H]`.
    pub w2_q: Vec<i8>,
    pub w2_scale: Vec<f32>,
    pub b2: Vec<f32>,
    /// Saccadion 15 (`format >= 2`): LC4 Looming Threat Synapse `[S * H * 12]` injected into convergence `h2`.
    pub w_lc4: Vec<f32>,
    /// Value head `[S * 3 * H]` (WDL logits) and `[S * 3]`.
    pub wv: Vec<f32>,
    pub bv: Vec<f32>,
    /// Policy latent `[S * R * 2M]` INT8 with per-unit scales `[S * R]`, plus square tables
    /// `[384 * R]` / `[384]` for the from- and to-square readouts.
    pub wp_z_q: Vec<i8>,
    pub wp_z_scale: Vec<f32>,
    pub zfrom: Vec<f32>,
    pub bfrom: Vec<f32>,
    pub zto: Vec<f32>,
    pub bto: Vec<f32>,
    /// Derived from `ft_scale` (not stored in the file).
    act_lut: Vec<u8>,
}

impl CalyxNet {
    /// `(N, M, N*M, 2M)`
    #[inline]
    pub fn lens(&self) -> (usize, usize, usize, usize) {
        let n = self.cfg.acc_dim;
        let m = self.cfg.mbon_dim;
        (n, m, n * m, 2 * m)
    }

    /// Multiplier turning the population sum into the inhibition offset in 1/256 units.
    #[inline]
    fn o_scale(&self, beta: f32) -> f32 {
        beta * 256.0 / self.cfg.acc_dim as f32
    }
}

struct Rng(u64);

impl Rng {
    fn uni(&mut self, lo: f32, hi: f32) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        let u = (self.0 >> 11) as f32 * (1.0 / ((1u64 << 53) as f32));
        lo + (hi - lo) * u
    }

    fn vec(&mut self, cnt: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..cnt).map(|_| self.uni(lo, hi)).collect()
    }

    fn qi8(&mut self, cnt: usize, cap: f32) -> Vec<i8> {
        (0..cnt).map(|_| self.uni(-cap, cap).round().clamp(-127.0, 127.0) as i8).collect()
    }
}

fn push_f32s(out: &mut Vec<u8>, v: &[f32]) {
    out.reserve(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

fn push_i8s(out: &mut Vec<u8>, v: &[i8]) {
    out.extend(v.iter().map(|&q| q as u8));
}

/// Little-endian cursor over the file body.
struct Reader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> std::io::Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.buf.len())
            .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::InvalidData, "Truncated SACCALY1 file"))?;
        let s = &self.buf[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn f32s(&mut self, n: usize) -> std::io::Result<Vec<f32>> {
        Ok(self.take(n * 4)?.chunks_exact(4).map(|b| f32::from_le_bytes(b.try_into().unwrap())).collect())
    }

    fn i16s(&mut self, n: usize) -> std::io::Result<Vec<i16>> {
        Ok(self.take(n * 2)?.chunks_exact(2).map(|b| i16::from_le_bytes(b.try_into().unwrap())).collect())
    }

    fn i8s(&mut self, n: usize) -> std::io::Result<Vec<i8>> {
        Ok(self.take(n)?.iter().map(|&b| b as i8).collect())
    }
}

impl CalyxNet {
    /// Deterministic pseudo-random net on a sane magnitude scale (tests, smoke runs, parity).
    pub fn init_random(cfg: CalyxConfig, seed: u64) -> Self {
        cfg.check().expect("valid Calyx config");
        let (n, m, nm, m2) = (cfg.acc_dim, cfg.mbon_dim, cfg.acc_dim * cfg.mbon_dim, 2 * cfg.mbon_dim);
        let (h, s, r) = (cfg.h2_dim, cfg.stacks, cfg.policy_rank.max(1));
        let mut g = Rng(seed | 1);
        let ft_scale = 1.0 / 60.0;
        // ~32 pieces per row-sum give |acc| ~ 40: thresholds spread over -30..=70 gate a sane fraction.
        let thr_q = (0..n).map(|i| ((i * 37 % 101) as i32 - 30) as i16).collect();
        // The hidden state is push-pull signed; the runtime grid stores magnitudes, so the
        // inhibitory columns of the consumers are negated here exactly as the exporter does.
        let (mut w2_q, mut wp_z_q) = (g.qi8(s * h * m2, 1.0), g.qi8(s * r * m2, 1.0));
        for w in [&mut w2_q, &mut wp_z_q] {
            for (c, x) in w.iter_mut().enumerate() {
                if c % m >= m / 2 {
                    *x = -*x;
                }
            }
        }
        Self {
            format: CALYX_FORMAT,
            ft_q: g.qi8(HALFKA_DIM * n, 12.0),
            ft_scale,
            thr_q,
            apl_beta: [0.85, 0.85],
            mbon_q: g.qi8(s * nm, 1.6),
            mbon_scale: vec![0.35 / 127.0; s * m],
            mbon_bias: g.vec(s * m, -0.3, 0.3),
            w2_q,
            w2_scale: g.vec(s * h, 0.002, 0.006),
            b2: g.vec(s * h, -0.2, 0.2),
            w_lc4: Vec::new(),
            wv: g.vec(s * 3 * h, -0.5, 0.5),
            bv: vec![0.0; s * 3],
            wp_z_q,
            wp_z_scale: g.vec(s * r, 0.002, 0.006),
            zfrom: g.vec(POLICY_SQ_TABLE * r, -0.3, 0.3),
            bfrom: vec![0.0; POLICY_SQ_TABLE],
            zto: g.vec(POLICY_SQ_TABLE * r, -0.3, 0.3),
            bto: vec![0.0; POLICY_SQ_TABLE],
            act_lut: build_act_lut(ft_scale),
            cfg,
        }
    }

    /// Serializes the net in the `SACCALY1` layout (all little-endian):
    /// `magic[8] u32 format acc_dim mbon_dim h2_dim stacks policy_rank flags`,
    /// `f32 ft_scale[1] apl_beta[2]`, `i16 thr_q[N]`, `i8 ft_q[HALFKA_DIM*N]`,
    /// then per stack `i8 mbon[N*M] f32 mbon_scale[M] mbon_bias[M] i8 w2[H*2M] f32 w2_scale[H]
    /// b2[H] wv[3*H] bv[3] i8 wp_z[R*2M] f32 wp_z_scale[R]`, and if `R > 0`
    /// `f32 zfrom[384*R] bfrom[384] zto[384*R] bto[384]`.
    pub fn to_bytes(&self) -> Vec<u8> {
        let (n, m, nm, m2) = self.lens();
        let (h, s, r) = (self.cfg.h2_dim, self.cfg.stacks, self.cfg.policy_rank);
        let mut out = Vec::with_capacity(HALFKA_DIM * n + (1 << 20));
        out.extend_from_slice(&CALYX_MAGIC);
        out.extend_from_slice(&self.format.to_le_bytes());
        for v in [n, m, h, s, r, 0usize] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        push_f32s(&mut out, &[self.ft_scale]);
        push_f32s(&mut out, &self.apl_beta);
        for &t in &self.thr_q {
            out.extend_from_slice(&t.to_le_bytes());
        }
        push_i8s(&mut out, &self.ft_q);
        for st in 0..s {
            push_i8s(&mut out, &self.mbon_q[st * nm..(st + 1) * nm]);
            push_f32s(&mut out, &self.mbon_scale[st * m..(st + 1) * m]);
            push_f32s(&mut out, &self.mbon_bias[st * m..(st + 1) * m]);
            push_i8s(&mut out, &self.w2_q[st * h * m2..(st + 1) * h * m2]);
            push_f32s(&mut out, &self.w2_scale[st * h..(st + 1) * h]);
            push_f32s(&mut out, &self.b2[st * h..(st + 1) * h]);
            if self.format >= CALYX_FORMAT_V2 {
                push_f32s(&mut out, &self.w_lc4[st * h * LC4_LOOMING_DIM..(st + 1) * h * LC4_LOOMING_DIM]);
            }
            push_f32s(&mut out, &self.wv[st * 3 * h..(st + 1) * 3 * h]);
            push_f32s(&mut out, &self.bv[st * 3..(st + 1) * 3]);
            if r > 0 {
                push_i8s(&mut out, &self.wp_z_q[st * r * m2..(st + 1) * r * m2]);
                push_f32s(&mut out, &self.wp_z_scale[st * r..(st + 1) * r]);
            }
        }
        if r > 0 {
            push_f32s(&mut out, &self.zfrom);
            push_f32s(&mut out, &self.bfrom);
            push_f32s(&mut out, &self.zto);
            push_f32s(&mut out, &self.bto);
        }
        out
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        let mut w = BufWriter::new(std::fs::File::create(path)?);
        w.write_all(&self.to_bytes())?;
        w.flush()
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let mut buf = Vec::new();
        BufReader::new(std::fs::File::open(path)?).read_to_end(&mut buf)?;
        Self::from_bytes(&buf)
    }

    pub fn from_bytes(buf: &[u8]) -> std::io::Result<Self> {
        let bad = |msg: &str| std::io::Error::new(std::io::ErrorKind::InvalidData, msg.to_string());
        let head = Reader { buf, pos: 0 }.take(36).map_err(|_| bad("Invalid SACCALY1 magic header"))?;
        if head[..8] != CALYX_MAGIC {
            return Err(bad("Invalid SACCALY1 magic header"));
        }
        let format = u32::from_le_bytes(head[8..12].try_into().unwrap());
        if format != CALYX_FORMAT && format != CALYX_FORMAT_V2 {
            return Err(bad("Unsupported SACCALY1 format version"));
        }
        let dim = |off: usize| u32::from_le_bytes(head[off..off + 4].try_into().unwrap()) as usize;
        let cfg = CalyxConfig {
            acc_dim: dim(12),
            mbon_dim: dim(16),
            h2_dim: dim(20),
            stacks: dim(24),
            policy_rank: dim(28),
        };
        cfg.check()?;
        if dim(32) != 0 {
            return Err(bad("Unknown SACCALY1 flags"));
        }
        let (n, m, nm, m2) = (cfg.acc_dim, cfg.mbon_dim, cfg.acc_dim * cfg.mbon_dim, 2 * cfg.mbon_dim);
        let (h, s, r) = (cfg.h2_dim, cfg.stacks, cfg.policy_rank);
        let mut rd = Reader { buf, pos: 36 };
        let ft_scale = rd.f32s(1)?[0];
        let apl = rd.f32s(2)?;
        let apl_beta = [apl[0], apl[1]];
        let thr_q = rd.i16s(n)?;
        let ft_q = rd.i8s(HALFKA_DIM * n)?;
        if !(ft_scale.is_finite() && (1.0 / 256.0..=1.0).contains(&ft_scale)) {
            return Err(bad("Invalid feature scale"));
        }
        if apl_beta.iter().any(|&b| !(b.is_finite() && (0.0..=1.0).contains(&b))) {
            return Err(bad("Invalid APL gain"));
        }
        let (mut mbon_q, mut mbon_scale, mut mbon_bias) = (Vec::new(), Vec::new(), Vec::new());
        let (mut w2_q, mut w2_scale, mut b2, mut w_lc4) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let (mut wv, mut bv, mut wp_z_q, mut wp_z_scale) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for _ in 0..s {
            mbon_q.extend(rd.i8s(nm)?);
            mbon_scale.extend(rd.f32s(m)?);
            mbon_bias.extend(rd.f32s(m)?);
            w2_q.extend(rd.i8s(h * m2)?);
            w2_scale.extend(rd.f32s(h)?);
            b2.extend(rd.f32s(h)?);
            if format >= CALYX_FORMAT_V2 {
                w_lc4.extend(rd.f32s(h * LC4_LOOMING_DIM)?);
            }
            wv.extend(rd.f32s(3 * h)?);
            bv.extend(rd.f32s(3)?);
            if r > 0 {
                wp_z_q.extend(rd.i8s(r * m2)?);
                wp_z_scale.extend(rd.f32s(r)?);
            }
        }
        let (zfrom, bfrom, zto, bto) = if r > 0 {
            (
                rd.f32s(POLICY_SQ_TABLE * r)?,
                rd.f32s(POLICY_SQ_TABLE)?,
                rd.f32s(POLICY_SQ_TABLE * r)?,
                rd.f32s(POLICY_SQ_TABLE)?,
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new())
        };
        if rd.pos != buf.len() {
            return Err(bad("Trailing bytes in SACCALY1 file"));
        }
        let act_lut = build_act_lut(ft_scale);
        if act_lut.len() > ACT_LUT_MAX + 1 {
            return Err(bad("Feature scale too small for the activation table"));
        }
        Ok(Self {
            cfg,
            format,
            ft_q,
            ft_scale,
            thr_q,
            apl_beta,
            mbon_q,
            mbon_scale,
            mbon_bias,
            w2_q,
            w2_scale,
            b2,
            w_lc4,
            wv,
            bv,
            wp_z_q,
            wp_z_scale,
            zfrom,
            bfrom,
            zto,
            bto,
            act_lut,
        })
    }
}

// =====================================================================================
// Kernels (AVX2 with equivalent scalar twins; `SACCALYX_NO_SIMD=1` forces the twins)
// =====================================================================================

fn has_avx2() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static CACHED: OnceLock<bool> = OnceLock::new();
        *CACHED.get_or_init(|| {
            std::env::var_os("SACCALYX_NO_SIMD").is_none() && std::arch::is_x86_feature_detected!("avx2")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

// ---- scalar twins (reference semantics; the AVX2 kernels must match them exactly) ----

fn add_i8_row_i16_scalar(dst: &mut [i16], src: &[i8], sign: i32) {
    for (d, &s) in dst.iter_mut().zip(src.iter()) {
        *d = d.wrapping_add((s as i16).wrapping_mul(sign as i16));
    }
}

/// APL gate: returns the inhibition offset `o_q` (1/256 accumulator units) and the active cells.
fn apl_scan_scalar(acc: &[i16], thr: &[i16], k: f32, lut: &[u8], idx: &mut Vec<u16>, aq: &mut Vec<i32>) -> i32 {
    let sum: i32 = acc.iter().map(|&a| (a as i32).max(0)).sum();
    let o_q = (k * sum as f32).floor() as i32;
    let flo = o_q >> 8;
    let e_max = lut.len() - 1;
    for i in 0..acc.len() {
        let d = acc[i] as i32 - thr[i] as i32;
        if d > flo {
            let e = (((d << 8) - o_q) as usize).min(e_max);
            let q = lut[e];
            if q > 0 {
                idx.push(i as u16);
                aq.push(q as i32);
            }
        }
    }
    o_q
}

/// Continuous-activation variant of the gate (reference path, no lookup grid).
fn apl_scan_continuous(
    acc: &[i16],
    thr: &[i16],
    beta: f32,
    scale: f32,
    idx: &mut Vec<u16>,
    act: &mut Vec<f32>,
) {
    idx.clear();
    act.clear();
    let sum: i32 = acc.iter().map(|&a| (a as i32).max(0)).sum();
    let o = beta * sum as f32 / acc.len() as f32;
    let flo = o.floor() as i32;
    for i in 0..acc.len() {
        let d = acc[i] as i32 - thr[i] as i32;
        if d > flo {
            let c = (scale * (d as f32 - o)).clamp(0.0, 1.0);
            idx.push(i as u16);
            act.push(c * c * ACT_GRID);
        }
    }
}

/// `dst[0..M] += a * row` for one active Kenyon cell.
fn readout_row_scalar(dst: &mut [i32], a: i32, row: &[i8]) {
    for (d, &q) in dst.iter_mut().zip(row.iter()) {
        *d += a * q as i32;
    }
}

/// `out[r] = sum_c h_q[c] * w[r, c]` with unsigned 8-bit activations and INT8 weights.
fn matvec_u8i8_scalar(w: &[i8], hq: &[u8], rows: usize, cols: usize, out: &mut [i32]) {
    for r in 0..rows {
        let row = &w[r * cols..(r + 1) * cols];
        out[r] = (0..cols).map(|c| hq[c] as i32 * row[c] as i32).sum();
    }
}

// ---- dispatching wrappers ----

/// `dst += sign * src`, widening an INT8 row into the INT16 accumulator.
fn add_i8_row_i16(dst: &mut [i16], src: &[i8], sign: i32) {
    debug_assert_eq!(dst.len(), src.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && dst.len() % 32 == 0 {
        // SAFETY: AVX2 verified at runtime; equal lengths, multiple of 32.
        unsafe { add_i8_row_i16_avx2(dst, src, sign) };
        return;
    }
    add_i8_row_i16_scalar(dst, src, sign);
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn prefetch_row<T>(row: &[T]) {
    // SAFETY: a prefetch reads no value and never faults.
    unsafe {
        let mut p = row.as_ptr() as *const i8;
        let end = p.add(row.len() * std::mem::size_of::<T>());
        while p < end {
            std::arch::x86_64::_mm_prefetch(p, std::arch::x86_64::_MM_HINT_T0);
            p = p.add(64);
        }
    }
}
#[cfg(not(target_arch = "x86_64"))]
#[inline(always)]
fn prefetch_row<T>(_row: &[T]) {}

fn apl_scan(acc: &[i16], thr: &[i16], k: f32, lut: &[u8], idx: &mut Vec<u16>, aq: &mut Vec<i32>) -> i32 {
    debug_assert_eq!(acc.len(), thr.len());
    idx.clear();
    aq.clear();
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && acc.len() % 16 == 0 {
        // SAFETY: equal lengths, multiple of 16; AVX2 verified at runtime.
        return unsafe { apl_scan_avx2(acc, thr, k, lut, idx, aq) };
    }
    apl_scan_scalar(acc, thr, k, lut, idx, aq)
}

/// Sparse MBON readout of one hemisphere: `dst += sum_k a_q[k] * rows[idx[k]]`.
fn readout_sparse(dst: &mut [i32], rows: &[i8], idx: &[u16], aq: &[i32]) {
    let m = dst.len();
    debug_assert_eq!(idx.len(), aq.len());
    debug_assert!(rows.len() % m == 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && m % 32 == 0 && !idx.is_empty() {
        // SAFETY: AVX2 verified at runtime; `idx` values index rows of this table, `aq` values are
        // in 1..=127 (products fit INT16), and the INT32 sums stay far below overflow.
        unsafe { readout_sparse_avx2(dst, rows, idx, aq, m) };
        return;
    }
    for k in 0..idx.len() {
        let i = idx[k] as usize;
        readout_row_scalar(dst, aq[k], &rows[i * m..(i + 1) * m]);
    }
}

fn matvec_u8i8(w: &[i8], hq: &[u8], rows: usize, cols: usize, out: &mut [i32]) {
    debug_assert_eq!(w.len(), rows * cols);
    debug_assert_eq!(hq.len(), cols);
    debug_assert_eq!(out.len(), rows);
    #[cfg(target_arch = "x86_64")]
    if has_avx2() && cols % 32 == 0 {
        // SAFETY: AVX2 verified at runtime; lengths checked above; INT32 sums cannot overflow.
        unsafe { matvec_u8i8_avx2(w, hq, rows, cols, out) };
        return;
    }
    matvec_u8i8_scalar(w, hq, rows, cols, out);
}

// ---- AVX2 kernels ----

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn add_i8_row_i16_avx2(dst: &mut [i16], src: &[i8], sign: i32) {
    use std::arch::x86_64::*;
    unsafe {
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let zero = _mm256_setzero_si256();
        for c in (0..src.len()).step_by(32) {
            let lo = _mm_loadu_si128(sp.add(c) as *const __m128i);
            let hi = _mm_loadu_si128(sp.add(c + 16) as *const __m128i);
            let mut s0 = _mm256_cvtepi8_epi16(lo);
            let mut s1 = _mm256_cvtepi8_epi16(hi);
            if sign < 0 {
                s0 = _mm256_sub_epi16(zero, s0);
                s1 = _mm256_sub_epi16(zero, s1);
            }
            let d0 = _mm256_loadu_si256(dp.add(c) as *const __m256i);
            let d1 = _mm256_loadu_si256(dp.add(c + 16) as *const __m256i);
            _mm256_storeu_si256(dp.add(c) as *mut __m256i, _mm256_add_epi16(d0, s0));
            _mm256_storeu_si256(dp.add(c + 16) as *mut __m256i, _mm256_add_epi16(d1, s1));
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn hsum256(a: std::arch::x86_64::__m256i) -> i32 {
    use std::arch::x86_64::*;
    let lo = _mm256_castsi256_si128(a);
    let hi = _mm256_extracti128_si256::<1>(a);
    let s = _mm_add_epi32(lo, hi);
    let z = _mm_setzero_si128();
    let s64 = _mm_add_epi64(_mm_unpacklo_epi32(s, z), _mm_unpackhi_epi32(s, z));
    let s64 = _mm_add_epi64(s64, _mm_shuffle_epi32(s64, 0x0E));
    _mm_cvtsi128_si64(s64) as i32
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn apl_scan_avx2(acc: &[i16], thr: &[i16], k: f32, lut: &[u8], idx: &mut Vec<u16>, aq: &mut Vec<i32>) -> i32 {
    use std::arch::x86_64::*;
    unsafe {
        let (ap, tp, lp) = (acc.as_ptr(), thr.as_ptr(), lut.as_ptr());
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        // Pass 1: population activity S = sum(max(acc, 0)). Exact integers, so lane order is
        // irrelevant: four partial sums break the multiply-add latency chain.
        let mut run = [zero; 4];
        let mut c = 0usize;
        while c + 64 <= acc.len() {
            for r in run.iter_mut() {
                let a = _mm256_loadu_si256(ap.add(c) as *const __m256i);
                *r = _mm256_add_epi32(*r, _mm256_madd_epi16(_mm256_max_epi16(a, zero), ones));
                c += 16;
            }
        }
        let mut rest = zero;
        while c < acc.len() {
            let a = _mm256_loadu_si256(ap.add(c) as *const __m256i);
            rest = _mm256_add_epi32(rest, _mm256_madd_epi16(_mm256_max_epi16(a, zero), ones));
            c += 16;
        }
        let total = _mm256_add_epi32(
            _mm256_add_epi32(run[0], run[1]),
            _mm256_add_epi32(_mm256_add_epi32(run[2], run[3]), rest),
        );
        let mut t = [0i32; 8];
        _mm256_storeu_si256(t.as_mut_ptr() as *mut __m256i, total);
        let o_q = (k * (t.iter().sum::<i32>()) as f32).floor() as i32;
        // Pass 2: active <=> acc - thr > o_q >> 8, entirely in INT16, then one LUT byte per lane.
        let flo = _mm256_set1_epi16((o_q >> 8) as i16);
        let e_max = lut.len() - 1;
        let mut dd = [0i16; 16];
        for c in (0..acc.len()).step_by(16) {
            let d = _mm256_sub_epi16(
                _mm256_loadu_si256(ap.add(c) as *const __m256i),
                _mm256_loadu_si256(tp.add(c) as *const __m256i),
            );
            // One bit per lane (`cmpgt` sets both bytes of a true lane; keep the even one).
            let mut bits = _mm256_movemask_epi8(_mm256_cmpgt_epi16(d, flo)) as u32 & 0x5555_5555;
            if bits == 0 {
                continue;
            }
            _mm256_storeu_si256(dd.as_mut_ptr() as *mut __m256i, d);
            // Walking the set bits keeps the loop count predictable: per-lane `if`s would mispredict.
            while bits != 0 {
                let lane = (bits.trailing_zeros() >> 1) as usize;
                bits &= bits - 1;
                let e = ((((dd[lane] as i32) << 8) - o_q) as usize).min(e_max);
                let q = *lp.add(e);
                if q > 0 {
                    idx.push((c + lane) as u16);
                    aq.push(q as i32);
                }
            }
        }
        o_q
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn readout_sparse_avx2(dst: &mut [i32], rows: &[i8], idx: &[u16], aq: &[i32], m: usize) {
    use std::arch::x86_64::*;
    unsafe {
        let zero = _mm256_setzero_si256();
        let (dp, rp, ip, qp) = (dst.as_mut_ptr(), rows.as_ptr(), idx.as_ptr(), aq.as_ptr());
        // One pass per 32 MBON columns: the accumulators stay in registers across all active
        // cells, so a row costs one index load, one activation load and, per 16-column half,
        // one weight load, one widening and two multiply-adds.
        for c in (0..m).step_by(32) {
            let (mut e0, mut o0, mut e1, mut o1) = (zero, zero, zero, zero);
            for k in 0..idx.len() {
                let row = rp.add(*ip.add(k) as usize * m + c);
                let w0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(row as *const __m128i));
                let w1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(row.add(16) as *const __m128i));
                // `a` in the even INT16 lanes selects the even columns; shifted by 16 it selects
                // the odd ones (`madd` multiplies INT16 pairs, one of which is zero).
                let a_e = _mm256_set1_epi32(*qp.add(k));
                let a_o = _mm256_slli_epi32::<16>(a_e);
                e0 = _mm256_add_epi32(e0, _mm256_madd_epi16(w0, a_e));
                o0 = _mm256_add_epi32(o0, _mm256_madd_epi16(w0, a_o));
                e1 = _mm256_add_epi32(e1, _mm256_madd_epi16(w1, a_e));
                o1 = _mm256_add_epi32(o1, _mm256_madd_epi16(w1, a_o));
            }
            for (half, (acc_e, acc_o)) in [(0usize, (e0, o0)), (16, (e1, o1))] {
                let lo = _mm256_unpacklo_epi32(acc_e, acc_o);
                let hi = _mm256_unpackhi_epi32(acc_e, acc_o);
                _mm256_storeu_si256(dp.add(c + half) as *mut __m256i, _mm256_permute2x128_si256::<0x20>(lo, hi));
                _mm256_storeu_si256(dp.add(c + half + 8) as *mut __m256i, _mm256_permute2x128_si256::<0x31>(lo, hi));
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[allow(unsafe_op_in_unsafe_fn)]
#[target_feature(enable = "avx2")]
unsafe fn matvec_u8i8_avx2(w: &[i8], hq: &[u8], rows: usize, cols: usize, out: &mut [i32]) {
    use std::arch::x86_64::*;
    unsafe {
        let (ones, zero) = (_mm256_set1_epi16(1), _mm256_setzero_si256());
        let (wp, hp, op) = (w.as_ptr(), hq.as_ptr(), out.as_mut_ptr());
        let mut r = 0usize;
        // Four output rows share each activation load.
        while r + 4 <= rows {
            let (mut a0, mut a1, mut a2, mut a3) = (zero, zero, zero, zero);
            let base = wp.add(r * cols);
            for c in (0..cols).step_by(32) {
                let h = _mm256_loadu_si256(hp.add(c) as *const __m256i);
                a0 = _mm256_add_epi32(a0, _mm256_madd_epi16(_mm256_maddubs_epi16(h, _mm256_loadu_si256(base.add(c) as *const __m256i)), ones));
                a1 = _mm256_add_epi32(a1, _mm256_madd_epi16(_mm256_maddubs_epi16(h, _mm256_loadu_si256(base.add(cols + c) as *const __m256i)), ones));
                a2 = _mm256_add_epi32(a2, _mm256_madd_epi16(_mm256_maddubs_epi16(h, _mm256_loadu_si256(base.add(2 * cols + c) as *const __m256i)), ones));
                a3 = _mm256_add_epi32(a3, _mm256_madd_epi16(_mm256_maddubs_epi16(h, _mm256_loadu_si256(base.add(3 * cols + c) as *const __m256i)), ones));
            }
            *op.add(r) = hsum256(a0);
            *op.add(r + 1) = hsum256(a1);
            *op.add(r + 2) = hsum256(a2);
            *op.add(r + 3) = hsum256(a3);
            r += 4;
        }
        while r < rows {
            let mut a = zero;
            let base = wp.add(r * cols);
            for c in (0..cols).step_by(32) {
                let h = _mm256_loadu_si256(hp.add(c) as *const __m256i);
                a = _mm256_add_epi32(a, _mm256_madd_epi16(_mm256_maddubs_epi16(h, _mm256_loadu_si256(base.add(c) as *const __m256i)), ones));
            }
            *op.add(r) = hsum256(a);
            r += 1;
        }
    }
}

#[inline(always)]
fn screlu(x: f32) -> f32 {
    let c = if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x };
    c * c
}

/// Engine centipawns from a WDL distribution: `155 * logit(W + D/2)`, the exact inverse of the
/// logistic label mapping used by the data packer.
#[inline]
pub fn wdl_to_calyx_cp(wdl: [f32; 3]) -> f32 {
    let e = (wdl[0] - wdl[2]).clamp(-0.999, 0.999);
    (155.0 * ((1.0 + e) / (1.0 - e)).ln()).clamp(-2500.0, 2500.0)
}

// =====================================================================================
// Incremental accumulator stack
// =====================================================================================

#[derive(Clone, Copy, Debug)]
struct LazyDelta {
    dirty: bool,
    is_null: bool,
    mv: Move,
    captured: Option<Piece>,
    us: Color,
    moving: Piece,
    placed: Piece,
}

impl Default for LazyDelta {
    fn default() -> Self {
        Self {
            dirty: false,
            is_null: false,
            mv: Move::NULL,
            captured: None,
            us: Color::White,
            moving: Piece::Pawn,
            placed: Piece::Pawn,
        }
    }
}

/// Per-thread Lazy push/pop INT16 accumulator stack for both hemispheres at every ply.
/// Recording a move takes ~5 ns (zero 4 KB copy on pruned/TT-cut nodes!); accumulators
/// materialize on-demand inside `ensure_updated` bit-exact with `refresh`.
#[derive(Clone, Debug)]
pub struct CalyxStack {
    n: usize,
    /// `acc[ply * 2N + persp * N + dim]`
    acc: Vec<i16>,
    ksq: [u8; 2 * CALYX_MAX_PLY],
    deltas: [LazyDelta; CALYX_MAX_PLY],
}

impl CalyxStack {
    pub fn new(cfg: &CalyxConfig) -> Self {
        Self {
            n: cfg.acc_dim,
            acc: vec![0i16; CALYX_MAX_PLY * 2 * cfg.acc_dim],
            ksq: [4; 2 * CALYX_MAX_PLY],
            deltas: [LazyDelta::default(); CALYX_MAX_PLY],
        }
    }

    /// Read-only accumulator of one hemisphere at `ply`.
    #[inline]
    pub fn hemisphere(&self, ply: usize, persp: Color) -> &[i16] {
        let base = ply * 2 * self.n + persp.index() * self.n;
        &self.acc[base..base + self.n]
    }

    #[inline]
    fn hemisphere_mut(&mut self, ply: usize, persp: Color) -> &mut [i16] {
        let base = ply * 2 * self.n + persp.index() * self.n;
        &mut self.acc[base..base + self.n]
    }

    /// Rebuilds both hemispheres of the root from the board.
    pub fn reset_root(&mut self, pos: &Position, net: &CalyxNet) {
        self.refresh(0, pos, Color::White, net);
        self.refresh(0, pos, Color::Black, net);
        self.deltas[0].dirty = false;
    }

    /// Full recompute of one hemisphere at `ply` (root, and the rare king-bucket crossing).
    pub fn refresh(&mut self, ply: usize, pos: &Position, persp: Color, net: &CalyxNet) {
        let n = self.n;
        let ksq = pos.king_square(persp);
        let mut feats = [0usize; 32];
        let mut count = 0;
        for c in [Color::White, Color::Black] {
            for p in Piece::ALL {
                for sq in pos.piece_bb(c, p) {
                    feats[count] = halfka_feature_index(persp, ksq, c, p, sq);
                    prefetch_row(&net.ft_q[feats[count] * n..(feats[count] + 1) * n]);
                    count += 1;
                }
            }
        }
        let dst = self.hemisphere_mut(ply, persp);
        dst.fill(0);
        for &f in &feats[..count] {
            add_i8_row_i16(dst, &net.ft_q[f * n..(f + 1) * n], 1);
        }
        self.ksq[ply * 2 + persp.index()] = ksq.0;
    }

    /// Records a null move lazily in O(1) (zero 4 KB accumulator copy!).
    #[inline]
    pub fn push_null_move(&mut self, ply: usize) {
        if ply + 1 >= CALYX_MAX_PLY {
            return;
        }
        self.ksq.copy_within(ply * 2..ply * 2 + 2, (ply + 1) * 2);
        self.deltas[ply + 1] = LazyDelta {
            dirty: true,
            is_null: true,
            ..LazyDelta::default()
        };
    }

    /// Records a move lazily in O(1) right after `pos.make_move(mv)` (zero 4 KB copy on pruned nodes!).
    #[inline]
    pub fn push_move(&mut self, ply: usize, mv: Move, captured: Option<Piece>, new_pos: &Position, _net: &CalyxNet) {
        if ply + 1 >= CALYX_MAX_PLY {
            return;
        }
        let them = new_pos.side_to_move;
        let us = them.flip();
        let to = mv.to_sq();
        let placed = new_pos.piece_at(to).map(|(_, p)| p).unwrap_or(Piece::Pawn);
        let moving = if mv.is_promotion() { Piece::Pawn } else { placed };
        self.ksq[(ply + 1) * 2] = new_pos.king_square(Color::White).0;
        self.ksq[(ply + 1) * 2 + 1] = new_pos.king_square(Color::Black).0;
        self.deltas[ply + 1] = LazyDelta {
            dirty: true,
            is_null: false,
            mv,
            captured,
            us,
            moving,
            placed,
        };
    }

    /// Materializes `ply`'s accumulators on-demand from the nearest clean ancestor (100% bit-exact with `refresh`).
    #[inline]
    pub fn ensure_updated(&mut self, ply: usize, pos: &Position, net: &CalyxNet) {
        if ply >= CALYX_MAX_PLY || !self.deltas[ply].dirty {
            return;
        }
        let mut base = ply;
        while base > 0 && self.deltas[base].dirty {
            base -= 1;
        }
        let n = self.n;
        let len = 2 * n;
        for persp in [Color::White, Color::Black] {
            let pi = persp.index();
            let base_ksq = Square::new(self.ksq[base * 2 + pi]);
            let base_bkt = king_bucket(base_ksq, persp);
            let mut crossed = false;
            for p in (base + 1)..=ply {
                if king_bucket(Square::new(self.ksq[p * 2 + pi]), persp) != base_bkt {
                    crossed = true;
                    break;
                }
            }
            if crossed {
                self.refresh(ply, pos, persp, net);
                continue;
            }
            // Copy clean ancestor -> ply ONCE, then apply all intermediate non-null deltas in-place!
            self.acc.copy_within(
                base * len + pi * n..base * len + (pi + 1) * n,
                ply * len + pi * n,
            );
            for p in (base + 1)..=ply {
                let d = self.deltas[p];
                if d.is_null {
                    continue;
                }
                let us = d.us;
                let them = us.flip();
                let from = d.mv.from_sq();
                let to = d.mv.to_sq();
                let cap_sq = if d.mv.is_en_passant() {
                    match us {
                        Color::White => Square::new(to.0 - 8),
                        Color::Black => Square::new(to.0 + 8),
                    }
                } else {
                    to
                };
                let rook = if d.mv.is_castle() {
                    Some(match (us, d.mv.flags_raw()) {
                        (Color::White, f) if f == MoveFlags::KingCastle as u8 => (Square::new(7), Square::new(5)),
                        (Color::White, _) => (Square::new(0), Square::new(3)),
                        (Color::Black, f) if f == MoveFlags::KingCastle as u8 => (Square::new(63), Square::new(61)),
                        (Color::Black, _) => (Square::new(56), Square::new(59)),
                    })
                } else {
                    None
                };
                let mut feats = [(0usize, 0i32); 6];
                let mut cnt = 0usize;
                feats[cnt] = (halfka_feature_index(persp, base_ksq, us, d.placed, to), 1);
                cnt += 1;
                feats[cnt] = (halfka_feature_index(persp, base_ksq, us, d.moving, from), -1);
                cnt += 1;
                if let Some(cp) = d.captured {
                    feats[cnt] = (halfka_feature_index(persp, base_ksq, them, cp, cap_sq), -1);
                    cnt += 1;
                }
                if let Some((rf, rt)) = rook {
                    feats[cnt] = (halfka_feature_index(persp, base_ksq, us, Piece::Rook, rt), 1);
                    cnt += 1;
                    feats[cnt] = (halfka_feature_index(persp, base_ksq, us, Piece::Rook, rf), -1);
                    cnt += 1;
                }
                for &(fi, _) in &feats[..cnt] {
                    prefetch_row(&net.ft_q[fi * n..(fi + 1) * n]);
                }
                let dst = &mut self.acc[ply * len + pi * n..ply * len + (pi + 1) * n];
                for &(fi, sign) in &feats[..cnt] {
                    add_i8_row_i16(dst, &net.ft_q[fi * n..(fi + 1) * n], sign);
                }
            }
        }
        self.deltas[ply].dirty = false;
    }
}

// =====================================================================================
// Evaluation
// =====================================================================================

/// Result of one evaluation (fixed-size, zero heap allocation).
#[derive(Clone, Debug)]
pub struct CalyxEval {
    pub cp: i32,
    pub wdl: [f32; 3],
    /// Push-pull MBON vector `[stm (M) | opp (M)]` on the 127 grid: the shared hidden state.
    pub hq: [u8; CALYX_MAX_M2],
    pub h_len: usize,
    /// Policy latent; valid up to `z_len` after [`calyx_policy_prepare`].
    pub z: [f32; CALYX_MAX_R],
    pub z_len: usize,
    /// Horizontal-mirror half of the side-to-move's king bucket (policy table selector).
    pub mirror: bool,
    pub active: usize,
    pub stack: usize,
}

impl Default for CalyxEval {
    fn default() -> Self {
        Self {
            cp: 0,
            wdl: [0.0, 1.0, 0.0],
            hq: [0; CALYX_MAX_M2],
            h_len: 0,
            z: [0.0; CALYX_MAX_R],
            z_len: 0,
            mirror: false,
            active: 0,
            stack: 0,
        }
    }
}

/// Reusable scratch buffers for the hot path.
#[derive(Clone, Debug)]
pub struct CalyxWork {
    idx: [Vec<u16>; 2],
    aq: [Vec<i32>; 2],
    mbon_acc: [Vec<i32>; 2],
    /// Continuous activations and float MBON sums (reference path only).
    act: [Vec<f32>; 2],
    mbon_f: [Vec<f32>; 2],
}

impl CalyxWork {
    pub fn new(cfg: &CalyxConfig) -> Self {
        Self {
            idx: std::array::from_fn(|_| Vec::with_capacity(cfg.acc_dim / 6)),
            aq: std::array::from_fn(|_| Vec::with_capacity(cfg.acc_dim / 6)),
            mbon_acc: std::array::from_fn(|_| vec![0; cfg.mbon_dim]),
            act: std::array::from_fn(|_| Vec::with_capacity(cfg.acc_dim / 6)),
            mbon_f: std::array::from_fn(|_| vec![0.0; cfg.mbon_dim]),
        }
    }
}

/// Fast production evaluation (exact integer semantics, identical to the QAT export).
/// Automatically materializes lazy accumulators at `ply` before evaluating!
#[inline]
pub fn calyx_eval(
    stack: &mut CalyxStack,
    ply: usize,
    pos: &Position,
    net: &CalyxNet,
    ws: &mut CalyxWork,
    out: &mut CalyxEval,
) {
    stack.ensure_updated(ply, pos, net);
    let m = net.cfg.mbon_dim;
    let nm = net.cfg.acc_dim * m;
    let stm = pos.side_to_move;
    let stack_i = pos.calyx_regime_bucket().min(net.cfg.stacks - 1);
    let CalyxWork { idx, aq, mbon_acc, .. } = ws;

    // 1. APL gate per hemisphere (slot order follows the perspective: White = 0, Black = 1).
    for persp in [Color::White, Color::Black] {
        let pi = persp.index();
        apl_scan(
            stack.hemisphere(ply, persp),
            &net.thr_q,
            net.o_scale(net.apl_beta[pi]),
            &net.act_lut,
            &mut idx[pi],
            &mut aq[pi],
        );
    }
    out.active = idx[0].len() + idx[1].len();

    // 2. Sparse integer MBON readout: each hemisphere reads only its own active Kenyon cells.
    let rows = &net.mbon_q[stack_i * nm..(stack_i + 1) * nm];
    for hemi in 0..2 {
        let acc = &mut mbon_acc[hemi];
        acc.fill(0);
        readout_sparse(acc, rows, &idx[hemi], &aq[hemi]);
    }

    // 3. Push-pull (v1) or Pairwise Dendritic Coincidence (v2: e_val | e_val * i_val)!
    let mscale = &net.mbon_scale[stack_i * m..(stack_i + 1) * m];
    let mbias = &net.mbon_bias[stack_i * m..(stack_i + 1) * m];
    let (s_i, o_i) = (stm.index(), stm.flip().index());
    if net.format >= CALYX_FORMAT_V2 {
        let half_m = m / 2;
        for mm in 0..half_m {
            let es = screlu(mbon_acc[s_i][mm] as f32 * mscale[mm] + mbias[mm]);
            let is = screlu(mbon_acc[s_i][half_m + mm] as f32 * mscale[half_m + mm] + mbias[half_m + mm]);
            let eo = screlu(mbon_acc[o_i][mm] as f32 * mscale[mm] + mbias[mm]);
            let io = screlu(mbon_acc[o_i][half_m + mm] as f32 * mscale[half_m + mm] + mbias[half_m + mm]);
            out.hq[mm] = (es * ACT_GRID + 0.5).floor() as u8;
            out.hq[half_m + mm] = ((es * is) * ACT_GRID + 0.5).floor() as u8;
            out.hq[m + mm] = (eo * ACT_GRID + 0.5).floor() as u8;
            out.hq[m + half_m + mm] = ((eo * io) * ACT_GRID + 0.5).floor() as u8;
        }
    } else {
        for mm in 0..m {
            let hs = screlu(mbon_acc[s_i][mm] as f32 * mscale[mm] + mbias[mm]);
            let ho = screlu(mbon_acc[o_i][mm] as f32 * mscale[mm] + mbias[mm]);
            out.hq[mm] = (hs * ACT_GRID + 0.5).floor() as u8;
            out.hq[m + mm] = (ho * ACT_GRID + 0.5).floor() as u8;
        }
    }
    out.h_len = 2 * m;
    out.stack = stack_i;
    out.mirror = king_bucket(pos.king_square(stm), stm).1;
    calyx_heads(net, pos, out);
}

/// Continuous-activation reference used by parity tests (float gate, float readout).
pub fn calyx_eval_reference(
    stack: &mut CalyxStack,
    ply: usize,
    pos: &Position,
    net: &CalyxNet,
    ws: &mut CalyxWork,
    out: &mut CalyxEval,
) {
    stack.ensure_updated(ply, pos, net);
    let m = net.cfg.mbon_dim;
    let nm = net.cfg.acc_dim * m;
    let stm = pos.side_to_move;
    let stack_i = pos.calyx_regime_bucket().min(net.cfg.stacks - 1);
    let CalyxWork { idx, act, mbon_f, .. } = ws;
    for persp in [Color::White, Color::Black] {
        apl_scan_continuous(
            stack.hemisphere(ply, persp),
            &net.thr_q,
            net.apl_beta[persp.index()],
            net.ft_scale,
            &mut idx[persp.index()],
            &mut act[persp.index()],
        );
    }
    out.active = idx[0].len() + idx[1].len();
    let rows = &net.mbon_q[stack_i * nm..(stack_i + 1) * nm];
    for hemi in 0..2 {
        let acc = &mut mbon_f[hemi];
        acc.fill(0.0);
        for k in 0..idx[hemi].len() {
            let i = idx[hemi][k] as usize;
            let a = act[hemi][k];
            for mm in 0..m {
                acc[mm] += a * rows[i * m + mm] as f32;
            }
        }
    }
    let mscale = &net.mbon_scale[stack_i * m..(stack_i + 1) * m];
    let mbias = &net.mbon_bias[stack_i * m..(stack_i + 1) * m];
    let (s_i, o_i) = (stm.index(), stm.flip().index());
    out.h_len = 2 * m;
    if net.format >= CALYX_FORMAT_V2 {
        let half_m = m / 2;
        for mm in 0..half_m {
            let es = screlu(mbon_f[s_i][mm] * mscale[mm] + mbias[mm]);
            let is = screlu(mbon_f[s_i][half_m + mm] * mscale[half_m + mm] + mbias[half_m + mm]);
            let eo = screlu(mbon_f[o_i][mm] * mscale[mm] + mbias[mm]);
            let io = screlu(mbon_f[o_i][half_m + mm] * mscale[half_m + mm] + mbias[half_m + mm]);
            out.hq[mm] = (es * ACT_GRID + 0.5).floor().clamp(0.0, 127.0) as u8;
            out.hq[half_m + mm] = ((es * is) * ACT_GRID + 0.5).floor().clamp(0.0, 127.0) as u8;
            out.hq[m + mm] = (eo * ACT_GRID + 0.5).floor().clamp(0.0, 127.0) as u8;
            out.hq[m + half_m + mm] = ((eo * io) * ACT_GRID + 0.5).floor().clamp(0.0, 127.0) as u8;
        }
    } else {
        for mm in 0..m {
            let hs = screlu(mbon_f[s_i][mm] * mscale[mm] + mbias[mm]);
            let ho = screlu(mbon_f[o_i][mm] * mscale[mm] + mbias[mm]);
            out.hq[mm] = (hs * ACT_GRID + 0.5).floor().clamp(0.0, 127.0) as u8;
            out.hq[m + mm] = (ho * ACT_GRID + 0.5).floor().clamp(0.0, 127.0) as u8;
        }
    }
    out.stack = stack_i;
    out.mirror = king_bucket(pos.king_square(stm), stm).1;
    calyx_heads(net, pos, out);
}

/// Convergence layer and value head (with optional Saccadion-15 LC4 Looming Threat Synapse).
fn calyx_heads(net: &CalyxNet, pos: &Position, out: &mut CalyxEval) {
    let m2 = out.h_len;
    let (h_dim, s) = (net.cfg.h2_dim, out.stack);
    let mut pre = [0i32; CALYX_MAX_H];
    matvec_u8i8(
        &net.w2_q[s * h_dim * m2..(s + 1) * h_dim * m2],
        &out.hq[..m2],
        h_dim,
        m2,
        &mut pre[..h_dim],
    );
    let mut h2 = [0f32; CALYX_MAX_H];
    let sc2 = &net.w2_scale[s * h_dim..(s + 1) * h_dim];
    let b2 = &net.b2[s * h_dim..(s + 1) * h_dim];
    if net.format >= CALYX_FORMAT_V2 && net.w_lc4.len() >= (s + 1) * h_dim * LC4_LOOMING_DIM {
        let lc4 = extract_lc4_looming_12(pos);
        let wlc4 = &net.w_lc4[s * h_dim * LC4_LOOMING_DIM..(s + 1) * h_dim * LC4_LOOMING_DIM];
        for hh in 0..h_dim {
            let mut threat_sum = 0.0f32;
            let row = &wlc4[hh * LC4_LOOMING_DIM..(hh + 1) * LC4_LOOMING_DIM];
            for j in 0..LC4_LOOMING_DIM {
                threat_sum += row[j] * lc4[j];
            }
            h2[hh] = screlu(pre[hh] as f32 * sc2[hh] + b2[hh] + threat_sum);
        }
    } else {
        for hh in 0..h_dim {
            h2[hh] = screlu(pre[hh] as f32 * sc2[hh] + b2[hh]);
        }
    }
    let mut logits = [0f32; 3];
    crate::simd::matvec_f32(&net.wv[s * 3 * h_dim..(s + 1) * 3 * h_dim], &h2[..h_dim], 3, h_dim, &mut logits);
    for k in 0..3 {
        logits[k] += net.bv[s * 3 + k];
    }
    crate::simd::softmax_inplace(&mut logits);
    out.wdl = logits;
    out.cp = wdl_to_calyx_cp(logits).round() as i32;
    out.z_len = 0;
}

/// Computes the policy latent of an evaluation (idempotent; required before [`calyx_policy_score`]).
pub fn calyx_policy_prepare(net: &CalyxNet, ev: &mut CalyxEval) {
    let r = net.cfg.policy_rank;
    ev.z_len = 0;
    if r == 0 || ev.h_len == 0 {
        return;
    }
    let (m2, s) = (ev.h_len, ev.stack);
    let mut pre = [0i32; CALYX_MAX_R];
    matvec_u8i8(
        &net.wp_z_q[s * r * m2..(s + 1) * r * m2],
        &ev.hq[..m2],
        r,
        m2,
        &mut pre[..r],
    );
    let scale = &net.wp_z_scale[s * r..(s + 1) * r];
    for k in 0..r {
        ev.z[k] = pre[k] as f32 * scale[k];
    }
    ev.z_len = r;
}

/// Square of a piece in the mover's king-bucket frame (same folding as the HalfKA features).
#[inline]
fn policy_square(stm: Color, mirror: bool, pc: Piece, sq: Square) -> usize {
    let mut rel = sq.relative_to(stm);
    if mirror {
        rel = rel.flip_file();
    }
    pc.index() * 64 + rel.index()
}

/// Policy logit of a move: from-square + to-square readouts of the mover's own piece type.
pub fn calyx_policy_score(net: &CalyxNet, ev: &CalyxEval, stm: Color, mover: Piece, mv: Move) -> f32 {
    let r = net.cfg.policy_rank;
    if r == 0 || ev.z_len != r {
        return 0.0;
    }
    let fi = policy_square(stm, ev.mirror, mover, mv.from_sq()) * r;
    let ti = policy_square(stm, ev.mirror, mover, mv.to_sq()) * r;
    let (mut sf, mut st) = (net.bfrom[fi / r], net.bto[ti / r]);
    for k in 0..r {
        sf += ev.z[k] * net.zfrom[fi + k];
        st += ev.z[k] * net.zto[ti + k];
    }
    sf + st
}

#[cfg(test)]
mod tests {
    use super::*;
    use saccadion_chess::movegen::generate_legal;
    use saccadion_chess::types::MoveList;

    struct Rng(u64);
    impl Rng {
        fn pick(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 as usize) % n
        }
    }

    const FENS: [&str; 4] = [
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
    ];

    fn rebuild(net: &CalyxNet, ply: usize, pos: &Position) -> CalyxStack {
        let mut fresh = CalyxStack::new(&net.cfg);
        fresh.refresh(ply, pos, Color::White, net);
        fresh.refresh(ply, pos, Color::Black, net);
        fresh
    }

    #[test]
    fn incremental_accumulator_is_bit_exact_with_rebuild() {
        let net = CalyxNet::init_random(CalyxConfig::TINY, 7);
        let mut stack = CalyxStack::new(&net.cfg);
        let mut events = [0usize; 4]; // captures, king moves, castles, en passant / promotions
        for (fi, fen) in FENS.iter().enumerate() {
            let mut pos = Position::from_fen(fen).unwrap();
            stack.reset_root(&pos, &net);
            let mut ply = 0usize;
            let mut rng = Rng(101 + fi as u64);
            for step in 0..400 {
                stack.ensure_updated(ply, &pos, &net);
                let fresh = rebuild(&net, ply, &pos);
                assert!(
                    stack.hemisphere(ply, Color::White) == fresh.hemisphere(ply, Color::White),
                    "white differs: fen {fen} ply {ply} step {step}"
                );
                assert!(
                    stack.hemisphere(ply, Color::Black) == fresh.hemisphere(ply, Color::Black),
                    "black differs: fen {fen} ply {ply} step {step}"
                );
                let mut legal = MoveList::new();
                generate_legal(&mut pos, &mut legal);
                if legal.is_empty() || ply + 2 >= CALYX_MAX_PLY || pos.halfmove_clock >= 100 {
                    stack.reset_root(&pos, &net);
                    ply = 0;
                    continue;
                }
                let kings: Vec<Move> = legal
                    .as_slice()
                    .iter()
                    .copied()
                    .filter(|&m| pos.piece_at(m.from_sq()).map(|(_, p)| p == Piece::King).unwrap_or(false))
                    .collect();
                let specials: Vec<Move> = legal
                    .as_slice()
                    .iter()
                    .copied()
                    .filter(|&m| m.is_castle() || m.is_en_passant() || m.is_promotion())
                    .collect();
                let mv = if step < 4 && !specials.is_empty() {
                    specials[rng.pick(specials.len())]
                } else if !kings.is_empty() && rng.pick(3) == 0 {
                    kings[rng.pick(kings.len())]
                } else {
                    legal.as_slice()[rng.pick(legal.len())]
                };
                let (is_king_move, is_castle) = (
                    pos.piece_at(mv.from_sq()).map(|(_, p)| p == Piece::King).unwrap_or(false),
                    mv.is_castle(),
                );
                let undo = pos.make_move(mv);
                events[0] += usize::from(undo.captured.is_some());
                events[1] += usize::from(is_king_move);
                events[2] += usize::from(is_castle);
                events[3] += usize::from(mv.is_en_passant() || mv.is_promotion());
                stack.push_move(ply, mv, undo.captured, &pos, &net);
                ply += 1;
            }
        }
        assert!(events[0] > 30 && events[1] > 60 && events[2] > 0 && events[3] > 0, "coverage {events:?}");
    }

    #[test]
    fn null_move_copy_matches_rebuild() {
        let net = CalyxNet::init_random(CalyxConfig::TINY, 2);
        let mut pos = Position::from_fen(FENS[1]).unwrap();
        let mut stack = CalyxStack::new(&net.cfg);
        stack.reset_root(&pos, &net);
        stack.push_null_move(0);
        pos.make_null_move();
        stack.ensure_updated(1, &pos, &net);
        let fresh = rebuild(&net, 1, &pos);
        assert!(stack.hemisphere(1, Color::White) == fresh.hemisphere(1, Color::White));
        assert!(stack.hemisphere(1, Color::Black) == fresh.hemisphere(1, Color::Black));
    }

    #[test]
    fn fast_grid_evaluation_matches_continuous_reference() {
        let net = CalyxNet::init_random(CalyxConfig::TINY, 5);
        let mut stack = CalyxStack::new(&net.cfg);
        let mut ws = CalyxWork::new(&net.cfg);
        let (mut fast, mut reference) = (CalyxEval::default(), CalyxEval::default());
        let (mut max_diff, mut sum_active, mut n) = (0f32, 0usize, 0usize);
        let mut rng = Rng(77);
        for fen in FENS {
            let mut pos = Position::from_fen(fen).unwrap();
            stack.reset_root(&pos, &net);
            let mut ply = 0usize;
            for _ in 0..250 {
                let mut legal = MoveList::new();
                generate_legal(&mut pos, &mut legal);
                if legal.is_empty() || ply + 2 >= CALYX_MAX_PLY {
                    break;
                }
                calyx_eval(&mut stack, ply, &pos, &net, &mut ws, &mut fast);
                calyx_eval_reference(&mut stack, ply, &pos, &net, &mut ws, &mut reference);
                assert!(fast.cp.abs() <= 2500 && fast.wdl.iter().sum::<f32>() > 0.999);
                max_diff = max_diff.max((fast.cp - reference.cp).abs() as f32);
                sum_active += fast.active;
                n += 1;
                let mv = legal.as_slice()[rng.pick(legal.len())];
                let undo = pos.make_move(mv);
                stack.push_move(ply, mv, undo.captured, &pos, &net);
                ply += 1;
            }
        }
        let mean_active = sum_active as f32 / n.max(1) as f32;
        assert!(max_diff <= 6.0, "max cp diff {max_diff}");
        assert!(mean_active > 4.0 && mean_active < 80.0, "mean active KCs {mean_active}");
    }

    /// Horizontally mirrors a FEN (board files, castling rights, en-passant file).
    fn mirror_fen(fen: &str) -> String {
        let f: Vec<&str> = fen.split_whitespace().collect();
        let board: String = f[0]
            .split('/')
            .map(|row| row.chars().rev().collect::<String>())
            .collect::<Vec<_>>()
            .join("/");
        let cast: String = {
            let (k, q) = (f[2].contains('Q'), f[2].contains('K'));
            let (bk, bq) = (f[2].contains('q'), f[2].contains('k'));
            let s: String = [k.then_some('K'), q.then_some('Q'), bk.then_some('k'), bq.then_some('q')]
                .into_iter()
                .flatten()
                .collect();
            if s.is_empty() { "-".to_string() } else { s }
        };
        let ep = if f[3] == "-" {
            "-".to_string()
        } else {
            let b = f[3].as_bytes();
            format!("{}{}", (b'a' + (7 - (b[0] - b'a'))) as char, b[1] as char)
        };
        format!(
            "{} {} {} {} {} {}",
            board,
            f[1],
            cast,
            ep,
            f.get(4).copied().unwrap_or("0"),
            f.get(5).copied().unwrap_or("1")
        )
    }

    /// Castling is encoded king-from -> king-to on the e-file, which the mirror leaves in place:
    /// only the side (flags) and the destination file (g <-> c) swap.
    fn mirror_move(mv: Move) -> Move {
        let raw = mv.flags_raw();
        if mv.is_castle() {
            let swapped = if raw == MoveFlags::KingCastle as u8 {
                MoveFlags::QueenCastle as u16
            } else {
                MoveFlags::KingCastle as u16
            };
            return Move((swapped << 12) | (((mv.to_sq().0 ^ 4) as u16) << 6) | mv.from_sq().0 as u16);
        }
        Move(((raw as u16) << 12) | ((mv.to_sq().flip_file().0 as u16) << 6) | mv.from_sq().flip_file().0 as u16)
    }

    #[test]
    fn horizontal_mirror_symmetry_is_exact() {
        // Castling rights are dropped on both sides: the king must stand on the e-file for them,
        // and the e-file is not fixed by a horizontal mirror (e <-> d).
        let plain = |fen: &str| {
            let mut f: Vec<&str> = fen.split_whitespace().collect();
            f[2] = "-";
            f.join(" ")
        };
        let net = CalyxNet::init_random(CalyxConfig::TINY, 11);
        let mut stack = CalyxStack::new(&net.cfg);
        let mut ws = CalyxWork::new(&net.cfg);
        let (mut a, mut b) = (CalyxEval::default(), CalyxEval::default());
        let mut checked = 0usize;
        for fen in FENS {
            let fen = plain(fen);
            let mut pos = Position::from_fen(&fen).unwrap();
            let mut mpos = Position::from_fen(&mirror_fen(&fen)).unwrap();
            stack.reset_root(&pos, &net);
            calyx_eval(&mut stack, 0, &pos, &net, &mut ws, &mut a);
            calyx_policy_prepare(&net, &mut a);
            stack.reset_root(&mpos, &net);
            calyx_eval(&mut stack, 0, &mpos, &net, &mut ws, &mut b);
            calyx_policy_prepare(&net, &mut b);
            assert_eq!(a.cp, b.cp, "mirror cp {fen}");
            assert_eq!(a.wdl, b.wdl);
            assert!(a.hq[..a.h_len] == b.hq[..b.h_len]);
            assert!(a.z[..a.z_len] == b.z[..b.z_len]);
            let stm = pos.side_to_move;
            let mut legal = MoveList::new();
            let mut mlegal = MoveList::new();
            generate_legal(&mut pos, &mut legal);
            generate_legal(&mut mpos, &mut mlegal);
            let mut mirrored: Vec<u16> = mlegal.as_slice().iter().map(|&m| mirror_move(m).0).collect();
            let mut ours: Vec<u16> = legal.as_slice().iter().map(|&m| m.0).collect();
            mirrored.sort_unstable();
            ours.sort_unstable();
            assert_eq!(ours, mirrored, "mirror move set {fen}");
            for &mv in legal.as_slice() {
                let mover = pos.piece_at(mv.from_sq()).map(|(_, pc)| pc).unwrap();
                let mmv = mirror_move(mv);
                let (sa, sb) = (
                    calyx_policy_score(&net, &a, stm, mover, mv),
                    calyx_policy_score(&net, &b, stm, mover, mmv),
                );
                assert_eq!(sa.to_bits(), sb.to_bits(), "mirror policy {fen} {:?}", mv);
                checked += 1;
            }
        }
        assert!(checked > 100);
    }

    #[test]
    fn file_roundtrip_is_stable() {
        let net = CalyxNet::init_random(CalyxConfig::TINY, 9);
        let once = CalyxNet::from_bytes(&net.to_bytes()).unwrap();
        assert_eq!(&net, &once, "roundtrip must be lossless");
        let twice = CalyxNet::from_bytes(&once.to_bytes()).unwrap();
        assert_eq!(once, twice);
        let dir = std::env::temp_dir().join(format!("saccadion_calyx_test_{}.saccnet", std::process::id()));
        net.save(&dir).unwrap();
        assert_eq!(CalyxNet::load(&dir).unwrap(), net);
        let _ = std::fs::remove_file(dir);
        let mut truncated = net.to_bytes();
        truncated.truncate(truncated.len() - 1);
        assert!(CalyxNet::from_bytes(&truncated).is_err());
    }

    #[test]
    fn cp_mapping_inverts_logistic_labels() {
        // Label mapping of the packer at +100 cp: w = sigmoid((cp-90)/140), l = sigmoid(-(cp+90)/140).
        let a: f32 = -(100.0 - 90.0) / 140.0;
        let b: f32 = (100.0 + 90.0) / 140.0;
        let w = 1.0 / (1.0 + a.exp());
        let l = 1.0 / (1.0 + b.exp());
        let d = 1.0 - w - l;
        let cp = wdl_to_calyx_cp([w, d, l]);
        assert!((cp - 100.0).abs() < 1.5, "round trip gave {cp}");
        assert_eq!(wdl_to_calyx_cp([0.5, 0.0, 0.5]), 0.0);
    }

    #[test]
    fn avx2_kernels_match_scalar_twins() {
        let mut g = super::Rng(0xC0FFEE);
        let lut = build_act_lut(1.0 / 60.0);
        let simd = std::env::var_os("SACCALYX_NO_SIMD").is_none();
        for len in [32usize, 48, 64, 1024] {
            let src: Vec<i8> = g.qi8(len, 100.0);
            for sign in [1i32, -1] {
                let (mut d_scalar, mut d_simd) = (vec![77i16; len], vec![77i16; len]);
                add_i8_row_i16_scalar(&mut d_scalar, &src, sign);
                call_add(&mut d_simd, &src, sign, simd);
                assert_eq!(d_scalar, d_simd);
            }
            let acc: Vec<i16> = (0..len).map(|i| ((i * 37 % 251) as i32 - 125) as i16).collect();
            let thr: Vec<i16> = (0..len).map(|i| ((i * 53 % 97) as i32 - 40) as i16).collect();
            let mut total_active = 0usize;
            for beta in [0.0f32, 0.85, 1.0] {
                let k = beta * 256.0 / len as f32;
                let (mut i_scalar, mut i_simd) = (Vec::new(), Vec::new());
                let (mut q_scalar, mut q_simd) = (Vec::new(), Vec::new());
                let o_scalar = apl_scan_scalar(&acc, &thr, k, &lut, &mut i_scalar, &mut q_scalar);
                let o_simd = call_apl(&acc, &thr, k, &lut, &mut i_simd, &mut q_simd, simd);
                assert_eq!(i_scalar, i_simd, "apl_scan indices");
                assert_eq!(q_scalar, q_simd, "apl_scan grid activations");
                assert_eq!(o_scalar, o_simd, "apl_scan inhibition");
                assert!(q_scalar.iter().all(|&v| (1..=127).contains(&v)));
                total_active += q_scalar.len();
            }
            assert!(total_active > len / 8, "the parity data must exercise many active lanes");
            // Sparse readout: the same index list applied by both paths.
            let (mut i2, mut q2) = (Vec::new(), Vec::new());
            apl_scan_scalar(&acc, &thr, 0.85 * 256.0 / len as f32, &lut, &mut i2, &mut q2);
            let rows: Vec<i8> = g.qi8(len * 64, 1.9);
            let (mut d_scalar, mut d_simd) = (vec![0i32; 64], vec![0i32; 64]);
            for k in 0..i2.len() {
                readout_row_scalar(&mut d_scalar, q2[k], &rows[i2[k] as usize * 64..(i2[k] as usize + 1) * 64]);
            }
            call_readout(&mut d_simd, &rows, &i2, &q2, simd);
            assert_eq!(d_scalar, d_simd, "sparse readout");
        }
        // Dense u8 x i8 matvec (tail rows included).
        for (rows, cols) in [(64usize, 128usize), (32, 128), (5, 96), (7, 32)] {
            let w: Vec<i8> = g.qi8(rows * cols, 127.0);
            let hq: Vec<u8> = (0..cols).map(|c| ((c * 17 + cols) % 128) as u8).collect();
            let (mut o_scalar, mut o_simd) = (vec![0i32; rows], vec![0i32; rows]);
            matvec_u8i8_scalar(&w, &hq, rows, cols, &mut o_scalar);
            call_matvec(&mut o_simd, &w, &hq, rows, cols, simd);
            assert_eq!(o_scalar, o_simd, "matvec {rows}x{cols}");
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn call_add(d: &mut [i16], s: &[i8], sign: i32, simd: bool) {
        if simd && d.len() % 32 == 0 && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; equal lengths, multiple of 32.
            unsafe { add_i8_row_i16_avx2(d, s, sign) };
        } else {
            add_i8_row_i16_scalar(d, s, sign);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    fn call_add(d: &mut [i16], s: &[i8], sign: i32, _simd: bool) {
        add_i8_row_i16_scalar(d, s, sign);
    }

    #[cfg(target_arch = "x86_64")]
    fn call_apl(acc: &[i16], thr: &[i16], k: f32, lut: &[u8], i: &mut Vec<u16>, q: &mut Vec<i32>, simd: bool) -> i32 {
        if simd && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; equal lengths, multiple of 16.
            unsafe { apl_scan_avx2(acc, thr, k, lut, i, q) }
        } else {
            apl_scan_scalar(acc, thr, k, lut, i, q)
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    fn call_apl(acc: &[i16], thr: &[i16], k: f32, lut: &[u8], i: &mut Vec<u16>, q: &mut Vec<i32>, _simd: bool) -> i32 {
        apl_scan_scalar(acc, thr, k, lut, i, q)
    }

    #[cfg(target_arch = "x86_64")]
    fn call_readout(d: &mut [i32], rows: &[i8], idx: &[u16], aq: &[i32], simd: bool) {
        if simd && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; 64 outputs per row, activations in 1..=127.
            unsafe { readout_sparse_avx2(d, rows, idx, aq, 64) };
        } else {
            for k in 0..idx.len() {
                let i = idx[k] as usize;
                readout_row_scalar(d, aq[k], &rows[i * 64..(i + 1) * 64]);
            }
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    fn call_readout(d: &mut [i32], rows: &[i8], idx: &[u16], aq: &[i32], _simd: bool) {
        for k in 0..idx.len() {
            let i = idx[k] as usize;
            readout_row_scalar(d, aq[k], &rows[i * 64..(i + 1) * 64]);
        }
    }

    #[cfg(target_arch = "x86_64")]
    fn call_matvec(o: &mut [i32], w: &[i8], hq: &[u8], rows: usize, cols: usize, simd: bool) {
        if simd && std::arch::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 detected; lengths as in `matvec_u8i8`.
            unsafe { matvec_u8i8_avx2(w, hq, rows, cols, o) };
        } else {
            matvec_u8i8_scalar(w, hq, rows, cols, o);
        }
    }
    #[cfg(not(target_arch = "x86_64"))]
    fn call_matvec(o: &mut [i32], w: &[i8], hq: &[u8], rows: usize, cols: usize, _simd: bool) {
        matvec_u8i8_scalar(w, hq, rows, cols, o);
    }
/// Cost breakdown of every stage (development aid): `cargo test --release -p saccadion-nn
    /// --lib cost_breakdown -- --ignored --nocapture`. Reports the minimum of several runs.
    #[test]
    #[ignore = "timing only"]
    fn cost_breakdown() {
        use std::hint::black_box;
        use std::time::Instant;
        fn min_us<F: FnMut()>(iters: u32, mut f: F) -> f64 {
            let mut best = f64::MAX;
            for _ in 0..5 {
                let t = Instant::now();
                for _ in 0..iters {
                    f();
                }
                best = best.min(t.elapsed().as_secs_f64() * 1e6 / iters as f64);
            }
            best
        };
        for n in [512usize, 1024] {
            let mut cfg = CalyxConfig::PRO;
            cfg.acc_dim = n;
            let net = CalyxNet::init_random(cfg, 5);
            let pos = Position::from_fen(FENS[1]).unwrap();
            let mut stack = CalyxStack::new(&cfg);
            stack.reset_root(&pos, &net);
            let mut ws = CalyxWork::new(&cfg);
            let mut out = CalyxEval::default();
            let acc = stack.hemisphere(0, Color::White);
            let (mut idx, mut aq) = (Vec::new(), Vec::new());
            let k = net.o_scale(0.85);
            let t_gate = min_us(20000, || {
                let r = apl_scan(acc, &net.thr_q, k, &net.act_lut, &mut idx, &mut aq);
                black_box(r);
            });
            let n_active = idx.len();
            let t_gate0 = min_us(20000, || {
                let r = apl_scan(acc, &vec![20000i16; n], k, &net.act_lut, &mut idx, &mut aq);
                black_box(r);
            });
            let m = cfg.mbon_dim;
            let rows = &net.mbon_q[..n * m];
            let mut dst = vec![0i32; m];
            let mut full_idx: Vec<u16> = (0..n as u16).collect();
            let full_aq: Vec<i32> = vec![100; n];
            let t_read_all = min_us(3000, || {
                readout_sparse(&mut dst, rows, &full_idx, &full_aq);
                black_box(&dst);
            });
            full_idx.truncate(n / 10);
            let t_read_tenth = min_us(20000, || {
                readout_sparse(&mut dst, rows, &full_idx, &full_aq);
                black_box(&dst);
            });
            out.h_len = 2 * m;
            out.stack = 3;
            let t_heads = min_us(30000, || {
                calyx_heads(&net, &pos, &mut out);
                black_box(out.cp);
            });
            let t_pol = min_us(30000, || {
                calyx_policy_prepare(&net, &mut out);
                black_box(out.z[0]);
            });
            // push_move: cold rows (deep random walk over the whole table) and hot rows (the same
            // shallow choice replayed, as a search does when it revisits a position).
            let mut rng = Rng(31);
            let mut segments: Vec<Vec<(Move, Option<Piece>)>> = Vec::new();
            let mut walk = pos.clone();
            while segments.iter().map(Vec::len).sum::<usize>() < 20000 {
                let mut legal = MoveList::new();
                generate_legal(&mut walk, &mut legal);
                let restart = legal.is_empty() || segments.last().map_or(false, |s| s.len() >= 90);
                if restart || segments.is_empty() {
                    walk = pos.clone();
                    segments.push(Vec::new());
                    if restart {
                        continue;
                    }
                }
                let mv = legal.as_slice()[rng.pick(legal.len())];
                let undo = walk.make_move(mv);
                segments.last_mut().unwrap().push((mv, undo.captured));
            }
            let n_steps: usize = segments.iter().map(Vec::len).sum();
            let t_push_cold = min_us(2, || {
                for seg in &segments {
                    let mut p = pos.clone();
                    stack.reset_root(&p, &net);
                    for (ply, &(mv, cap)) in seg.iter().enumerate() {
                        let undo = p.make_move(mv);
                        stack.push_move(ply, mv, cap, &p, &net);
                        black_box(undo);
                    }
                }
            }) / n_steps as f64;
            let mut hot: Vec<(Move, Option<Piece>)> = Vec::new();
            {
                let mut p = pos.clone();
                let mut legal = MoveList::new();
                generate_legal(&mut p, &mut legal);
                for &mv in legal.as_slice() {
                    let undo = p.make_move(mv);
                    hot.push((mv, undo.captured));
                    p.unmake_move(mv, undo);
                }
            }
            let mut hp = pos.clone();
            stack.reset_root(&hp, &net);
            let t_push_hot = min_us(2000, || {
                for &(mv, cap) in &hot {
                    let undo = hp.make_move(mv);
                    stack.push_move(0, mv, cap, &hp, &net);
                    hp.unmake_move(mv, undo);
                }
                black_box(0u8);
            }) / hot.len().max(1) as f64;
            println!(
                "N={n}: gate {t_gate:.3} us ({n_active} active) | gate w/o extraction {t_gate0:.3} | readout all ({n}) {t_read_all:.3} us = {:.4}/row | readout 10% {t_read_tenth:.3} | heads {t_heads:.3} | policy latent {t_pol:.3} | push cold {t_push_cold:.3} us | push hot {t_push_hot:.3} us",
                t_read_all / n as f64
            );
        }
    }
}
