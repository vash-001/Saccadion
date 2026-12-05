//! CLI binary for packing PGN databases into organized train/val/traj 128-byte `.sacc` shards
//! and ultra-fast multi-threaded pre-decoding into memmap tensor caches for Colab TPU training.

use saccadion_chess::features::{
    extract_bilateral_sparse, extract_chess_graph_adj, extract_lateral_horn_features,
    extract_stream_b_board, LATERAL_HORN_DIM, STREAM_B_SQ_FEAT_DIM,
};
use saccadion_chess::movegen::generate_legal;
use saccadion_chess::position::Position;
use saccadion_chess::types::{Color, MoveList};
use saccadion_data::calyx_pack::{
    is_valid_standard_position, match_uci_in_list, read_calyx13_shard_raw, write_calyx13_shard,
    CalyxRecord, CALYX13_RECORD_BYTES, CALYX13_SHARD_MAGIC,
};
use saccadion_data::format::{read_sacc_shard, write_sacc_shard, SaccRecord};
use saccadion_data::pgn::parse_pgn_text;
use saccadion_data::pipeline::{extract_trajectory_windows, game_to_sacc_records};
use std::env;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

const MAX_SPARSE_CACHE: usize = 96;

#[inline(always)]
fn orient_move_u16(mv: u16, stm: u32) -> u16 {
    if stm == 0 || mv == 0 {
        mv
    } else {
        let u = ((mv >> 6) & 63) ^ 56;
        let v = (mv & 63) ^ 56;
        (u << 6) | v
    }
}

fn read_optional_concepts(shard_path: &Path, expected_len: usize) -> Vec<u16> {
    let mut name = shard_path.file_name().unwrap_or_default().to_os_string();
    name.push(".concepts.u16");
    let cpath = shard_path.with_file_name(name);
    if let Ok(mut f) = File::open(&cpath) {
        let mut buf = vec![0u8; expected_len * 2];
        if f.read_exact(&mut buf).is_ok() {
            let mut out = Vec::with_capacity(expected_len);
            for chunk in buf.chunks_exact(2) {
                out.push(u16::from_le_bytes([chunk[0], chunk[1]]));
            }
            return out;
        }
    }
    vec![0u16; expected_len]
}

fn read_optional_contrast(shard_path: &Path, expected_len: usize) -> Vec<u32> {
    let mut name = shard_path.file_name().unwrap_or_default().to_os_string();
    name.push(".contrast.u32");
    let cpath = shard_path.with_file_name(name);
    if let Ok(mut f) = File::open(&cpath) {
        let mut buf = vec![0u8; expected_len * 4];
        if f.read_exact(&mut buf).is_ok() {
            let mut out = Vec::with_capacity(expected_len);
            for chunk in buf.chunks_exact(4) {
                out.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            return out;
        }
    }
    vec![0u32; expected_len]
}

fn write_raw_slice<T>(path: &Path, data: &[T]) -> std::io::Result<()> {
    let f = File::create(path)?;
    let mut w = BufWriter::with_capacity(1 << 20, f);
    append_raw_slice(&mut w, data)?;
    w.flush()
}

fn append_raw_slice<T>(w: &mut BufWriter<File>, data: &[T]) -> std::io::Result<()> {
    let bytes = unsafe {
        std::slice::from_raw_parts(data.as_ptr() as *const u8, std::mem::size_of_val(data))
    };
    w.write_all(bytes)
}

fn run_predecode(out_cache_dir: &Path, shard_paths: &[PathBuf]) {
    let t0 = Instant::now();
    fs::create_dir_all(out_cache_dir).expect("create cache dir");

    let mut all_recs: Vec<SaccRecord> = Vec::new();
    let mut all_concepts: Vec<u16> = Vec::new();
    let mut all_contrast: Vec<u32> = Vec::new();
    for p in shard_paths {
        let (_is_traj, recs) = read_sacc_shard(p).unwrap_or_else(|e| {
            eprintln!("Failed to read shard {}: {}", p.display(), e);
            std::process::exit(1);
        });
        let concepts = read_optional_concepts(p, recs.len());
        let contrast = read_optional_contrast(p, recs.len());
        all_recs.extend(recs);
        all_concepts.extend(concepts);
        all_contrast.extend(contrast);
    }

    let n = all_recs.len();
    if n == 0 {
        eprintln!("No records found to predecode.");
        std::process::exit(1);
    }

    // Global Cross-Shard Fisher-Yates Interleaving when combining multiple training shards
    // (Games + Diverse Causal Puzzles + Blunder/Brilliant Contrastive + Survival) -> zero spikes!
    if shard_paths.len() > 1 && n > 1 {
        let mut rng_s: u64 = 0x5ACC_AD10_5A11_7777;
        for idx in (1..n).rev() {
            rng_s = rng_s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let swap_i = (z as usize) % (idx + 1);
            all_recs.swap(idx, swap_i);
            all_concepts.swap(idx, swap_i);
            all_contrast.swap(idx, swap_i);
        }
    }
    // Orient blunder_move (low 12 bits of contrast u32) to STM perspective identically to top4_moves!
    for i in 0..n {
        let c = all_contrast[i];
        let bmv = (c & 0x0FFF) as u16;
        if bmv != 0 {
            let stm = all_recs[i].meta_flags & 1;
            let oriented = orient_move_u16(bmv, stm) as u32;
            all_contrast[i] = (c & !0x0FFF) | (oriented & 0x0FFF);
        }
    }

    // Chunked Streaming Pre-Decode (Saccadion-12.1): uses fixed ~446 MB RAM even for 50M+ positions!
    const STREAM_CHUNK: usize = 65_536;
    let buf_cap = n.min(STREAM_CHUNK);
    let mut sp_stm = vec![-1i16; buf_cap * MAX_SPARSE_CACHE];
    let mut sp_opp = vec![-1i16; buf_cap * MAX_SPARSE_CACHE];
    let mut board_i8 = vec![0i8; buf_cap * 64 * STREAM_B_SQ_FEAT_DIM];
    let mut graph_adj_u32 = vec![0u32; buf_cap * 6 * 64 * 2];
    let mut lh_feat = vec![0.0f32; buf_cap * LATERAL_HORN_DIM];
    let mut phase = vec![0u8; buf_cap];
    let mut wdl = vec![0.0f32; buf_cap * 3];
    let mut top4_m = vec![0u16; buf_cap * 4];
    let mut top4_p = vec![0.0f32; buf_cap * 4];
    let mut next_mv = vec![0u16; buf_cap];
    let mut pressure = vec![0.0f32; buf_cap * 5];
    let mut lh_targets = vec![0.0f32; buf_cap * 4];
    let mut vol = vec![0.0f32; buf_cap];
    let mut threat_64 = vec![0u8; buf_cap * 64];

    let mut w_sp_stm = BufWriter::with_capacity(1 << 20, File::create(out_cache_dir.join("sparse_stm.i16")).expect("create sparse_stm"));
    let mut w_sp_opp = BufWriter::with_capacity(1 << 20, File::create(out_cache_dir.join("sparse_opp.i16")).expect("create sparse_opp"));
    let mut w_bd = BufWriter::with_capacity(2 << 20, File::create(out_cache_dir.join("board_feats.i8")).expect("create board_feats"));
    let mut w_gadj = BufWriter::with_capacity(2 << 20, File::create(out_cache_dir.join("graph_adj.u32")).expect("create graph_adj"));
    let mut w_lh = BufWriter::with_capacity(1 << 20, File::create(out_cache_dir.join("lh_feat.f32")).expect("create lh_feat"));
    let mut w_ph = BufWriter::with_capacity(1 << 18, File::create(out_cache_dir.join("phase.u8")).expect("create phase"));
    let mut w_wdl = BufWriter::with_capacity(1 << 18, File::create(out_cache_dir.join("wdl.f32")).expect("create wdl"));
    let mut w_t4m = BufWriter::with_capacity(1 << 18, File::create(out_cache_dir.join("top4_moves.u16")).expect("create top4_moves"));
    let mut w_t4p = BufWriter::with_capacity(1 << 18, File::create(out_cache_dir.join("top4_probs.f32")).expect("create top4_probs"));
    let mut w_nm = BufWriter::with_capacity(1 << 18, File::create(out_cache_dir.join("next_move.u16")).expect("create next_move"));
    let mut w_pr = BufWriter::with_capacity(1 << 18, File::create(out_cache_dir.join("pressure.f32")).expect("create pressure"));
    let mut w_lht = BufWriter::with_capacity(1 << 18, File::create(out_cache_dir.join("lh_targets.f32")).expect("create lh_targets"));
    let mut w_vol = BufWriter::with_capacity(1 << 18, File::create(out_cache_dir.join("vol.f32")).expect("create vol"));
    let mut w_th = BufWriter::with_capacity(1 << 20, File::create(out_cache_dir.join("threat_64.u8")).expect("create threat_64"));

    let n_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .min(n.max(1));
    let calyx_counts: [std::sync::atomic::AtomicUsize; 8] = std::array::from_fn(|_| std::sync::atomic::AtomicUsize::new(0));
    let calyx_ref = &calyx_counts;

    for chunk_start in (0..n).step_by(STREAM_CHUNK) {
        let clen = (n - chunk_start).min(STREAM_CHUNK);
        let chunk_recs = &all_recs[chunk_start..chunk_start + clen];
        sp_stm[..clen * MAX_SPARSE_CACHE].fill(-1i16);
        sp_opp[..clen * MAX_SPARSE_CACHE].fill(-1i16);
        let t_chunk = (clen + n_threads - 1) / n_threads;

        std::thread::scope(|scope| {
            let mut rem_sp_s = &mut sp_stm[..clen * MAX_SPARSE_CACHE];
            let mut rem_sp_o = &mut sp_opp[..clen * MAX_SPARSE_CACHE];
            let mut rem_bd = &mut board_i8[..clen * 64 * STREAM_B_SQ_FEAT_DIM];
            let mut rem_gadj = &mut graph_adj_u32[..clen * 6 * 64 * 2];
            let mut rem_lh = &mut lh_feat[..clen * LATERAL_HORN_DIM];
            let mut rem_ph = &mut phase[..clen];
            let mut rem_wdl = &mut wdl[..clen * 3];
            let mut rem_t4m = &mut top4_m[..clen * 4];
            let mut rem_t4p = &mut top4_p[..clen * 4];
            let mut rem_nm = &mut next_mv[..clen];
            let mut rem_pr = &mut pressure[..clen * 5];
            let mut rem_lht = &mut lh_targets[..clen * 4];
            let mut rem_vol = &mut vol[..clen];
            let mut rem_th = &mut threat_64[..clen * 64];

            for start in (0..clen).step_by(t_chunk.max(1)) {
                let len = (clen - start).min(t_chunk.max(1));
                let recs_slice = &chunk_recs[start..start + len];

                let (c_sp_s, rest) = rem_sp_s.split_at_mut(len * MAX_SPARSE_CACHE);
                rem_sp_s = rest;
                let (c_sp_o, rest) = rem_sp_o.split_at_mut(len * MAX_SPARSE_CACHE);
                rem_sp_o = rest;
                let (c_bd, rest) = rem_bd.split_at_mut(len * 64 * STREAM_B_SQ_FEAT_DIM);
                rem_bd = rest;
                let (c_gadj, rest) = rem_gadj.split_at_mut(len * 6 * 64 * 2);
                rem_gadj = rest;
                let (c_lh, rest) = rem_lh.split_at_mut(len * LATERAL_HORN_DIM);
                rem_lh = rest;
                let (c_ph, rest) = rem_ph.split_at_mut(len);
                rem_ph = rest;
                let (c_wdl, rest) = rem_wdl.split_at_mut(len * 3);
                rem_wdl = rest;
                let (c_t4m, rest) = rem_t4m.split_at_mut(len * 4);
                rem_t4m = rest;
                let (c_t4p, rest) = rem_t4p.split_at_mut(len * 4);
                rem_t4p = rest;
                let (c_nm, rest) = rem_nm.split_at_mut(len);
                rem_nm = rest;
                let (c_pr, rest) = rem_pr.split_at_mut(len * 5);
                rem_pr = rest;
                let (c_lht, rest) = rem_lht.split_at_mut(len * 4);
                rem_lht = rest;
                let (c_vol, rest) = rem_vol.split_at_mut(len);
                rem_vol = rest;
                let (c_th, rest) = rem_th.split_at_mut(len * 64);
                rem_th = rest;

                scope.spawn(move || {
                    let mut local_calyx = [0usize; 8];
                    for (i, rec) in recs_slice.iter().enumerate() {
                        let pos = rec.to_position();
                        local_calyx[pos.calyx_regime_bucket() & 7] += 1;
                        let (fs, fo) = extract_bilateral_sparse(&pos);
                        let dst_s = &mut c_sp_s[i * MAX_SPARSE_CACHE..(i + 1) * MAX_SPARSE_CACHE];
                        for (k, &idx) in fs.as_slice().iter().take(MAX_SPARSE_CACHE).enumerate() {
                            dst_s[k] = idx as i16;
                        }
                        let dst_o = &mut c_sp_o[i * MAX_SPARSE_CACHE..(i + 1) * MAX_SPARSE_CACHE];
                        for (k, &idx) in fo.as_slice().iter().take(MAX_SPARSE_CACHE).enumerate() {
                            dst_o[k] = idx as i16;
                        }

                        let bd = extract_stream_b_board(&pos);
                        let dst_bd =
                            &mut c_bd[i * 64 * STREAM_B_SQ_FEAT_DIM..(i + 1) * 64 * STREAM_B_SQ_FEAT_DIM];
                        for sq in 0..64 {
                            let base = sq * STREAM_B_SQ_FEAT_DIM;
                            for f in 0..STREAM_B_SQ_FEAT_DIM {
                                dst_bd[base + f] = (bd[sq][f] * 127.0).round().clamp(-127.0, 127.0) as i8;
                            }
                        }

                        let gadj = extract_chess_graph_adj(&pos);
                        let dst_g = &mut c_gadj[i * 768..(i + 1) * 768];
                        for k in 0..6 {
                            for u in 0..64 {
                                let bits = gadj[k][u];
                                let off = (k * 64 + u) * 2;
                                dst_g[off] = bits as u32;
                                dst_g[off + 1] = (bits >> 32) as u32;
                            }
                        }

                        let lh = extract_lateral_horn_features(&pos);
                        c_lh[i * LATERAL_HORN_DIM..(i + 1) * LATERAL_HORN_DIM].copy_from_slice(&lh);

                        let stm = rec.meta_flags & 1;
                        c_ph[i] = ((rec.meta_flags >> 17) & 0x07) as u8;
                        c_wdl[i * 3..(i + 1) * 3].copy_from_slice(&rec.wdl_target);
                        for k in 0..4 {
                            c_t4m[i * 4 + k] = orient_move_u16(rec.top4_moves[k], stm);
                        }
                        let mut psum = 0.0f32;
                        let mut pf = [0.0f32; 4];
                        for k in 0..4 {
                            pf[k] = (rec.top4_probs_u16[k] as f32) / 65535.0;
                            psum += pf[k];
                        }
                        let inv = 1.0 / psum.max(1e-6);
                        for k in 0..4 {
                            c_t4p[i * 4 + k] = pf[k] * inv;
                        }
                        c_nm[i] = orient_move_u16(rec.next_move_u16, stm);
                        c_pr[i * 5..(i + 1) * 5].copy_from_slice(&rec.pressure_targets);
                        c_lht[i * 4..(i + 1) * 4].copy_from_slice(&rec.lh_targets);
                        c_vol[i] = rec.volatility;
                        let tm = rec.threat_mask_stm;
                        for sq in 0..64 {
                            c_th[i * 64 + sq] = if (tm & (1u64 << sq)) != 0 { 1 } else { 0 };
                        }
                    }
                    for b in 0..8 {
                        calyx_ref[b].fetch_add(local_calyx[b], std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });

        append_raw_slice(&mut w_sp_stm, &sp_stm[..clen * MAX_SPARSE_CACHE]).expect("write sparse_stm");
        append_raw_slice(&mut w_sp_opp, &sp_opp[..clen * MAX_SPARSE_CACHE]).expect("write sparse_opp");
        append_raw_slice(&mut w_bd, &board_i8[..clen * 64 * STREAM_B_SQ_FEAT_DIM]).expect("write board_feats");
        append_raw_slice(&mut w_gadj, &graph_adj_u32[..clen * 6 * 64 * 2]).expect("write graph_adj");
        append_raw_slice(&mut w_lh, &lh_feat[..clen * LATERAL_HORN_DIM]).expect("write lh_feat");
        append_raw_slice(&mut w_ph, &phase[..clen]).expect("write phase");
        append_raw_slice(&mut w_wdl, &wdl[..clen * 3]).expect("write wdl");
        append_raw_slice(&mut w_t4m, &top4_m[..clen * 4]).expect("write top4_moves");
        append_raw_slice(&mut w_t4p, &top4_p[..clen * 4]).expect("write top4_probs");
        append_raw_slice(&mut w_nm, &next_mv[..clen]).expect("write next_move");
        append_raw_slice(&mut w_pr, &pressure[..clen * 5]).expect("write pressure");
        append_raw_slice(&mut w_lht, &lh_targets[..clen * 4]).expect("write lh_targets");
        append_raw_slice(&mut w_vol, &vol[..clen]).expect("write vol");
        append_raw_slice(&mut w_th, &threat_64[..clen * 64]).expect("write threat_64");
    }

    w_sp_stm.flush().expect("flush sparse_stm");
    w_sp_opp.flush().expect("flush sparse_opp");
    w_bd.flush().expect("flush board_feats");
    w_gadj.flush().expect("flush graph_adj");
    w_lh.flush().expect("flush lh_feat");
    w_ph.flush().expect("flush phase");
    w_wdl.flush().expect("flush wdl");
    w_t4m.flush().expect("flush top4_moves");
    w_t4p.flush().expect("flush top4_probs");
    w_nm.flush().expect("flush next_move");
    w_pr.flush().expect("flush pressure");
    w_lht.flush().expect("flush lh_targets");
    w_vol.flush().expect("flush vol");
    w_th.flush().expect("flush threat_64");
    write_raw_slice(&out_cache_dir.join("causal_bits.u16"), &all_concepts).expect("write causal_bits");
    write_raw_slice(&out_cache_dir.join("contrast.u32"), &all_contrast).expect("write contrast");

    let meta_json = format!(
        "{{\"count\": {}, \"max_sparse\": {}, \"version\": 8, \"num_shards\": {}}}",
        n,
        MAX_SPARSE_CACHE,
        shard_paths.len()
    );
    fs::write(out_cache_dir.join("meta.json"), meta_json).expect("write meta.json");

    let dt = t0.elapsed().as_secs_f64();
    let cc: Vec<usize> = calyx_counts
        .iter()
        .map(|a| a.load(std::sync::atomic::Ordering::Relaxed))
        .collect();
    let nf = (n as f64).max(1.0);
    println!(
        "Rust predecoded {} records across {} threads in {:.2}s ({:.0} pos/s) -> {}",
        n,
        n_threads,
        dt,
        n as f64 / dt.max(1e-6),
        out_cache_dir.display()
    );
    println!(
        "  Calyx-8 MoE Coverage: B0(PawnK)={:.1}% B1(Minor)={:.1}% B2(Rook)={:.1}% B3(NoQ)={:.1}% B4(QEnd)={:.1}% B5(SacAsym)={:.1}% B6(OpenQ)={:.1}% B7(Closed)={:.1}%",
        100.0 * cc[0] as f64 / nf,
        100.0 * cc[1] as f64 / nf,
        100.0 * cc[2] as f64 / nf,
        100.0 * cc[3] as f64 / nf,
        100.0 * cc[4] as f64 / nf,
        100.0 * cc[5] as f64 / nf,
        100.0 * cc[6] as f64 / nf,
        100.0 * cc[7] as f64 / nf,
    );
}

fn run_pack_calyx_tsv(input: &Path, output: &Path) {
    let t0 = Instant::now();
    // Warm up magic bitboards once on main thread before spawning worker threads!
    {
        let mut warm = Position::startpos();
        let mut wl = MoveList::new();
        generate_legal(&mut warm, &mut wl);
    }

    let f = File::open(input).expect("open tsv");
    let mut reader = BufReader::with_capacity(4 << 20, f);
    let out_f = File::create(output).expect("create sc13");
    let mut w = BufWriter::with_capacity(4 << 20, out_f);
    // Write placeholder 16-byte header, patch exact count at end!
    w.write_all(&CALYX13_SHARD_MAGIC).expect("magic");
    w.write_all(&1u32.to_le_bytes()).expect("ver");
    w.write_all(&0u32.to_le_bytes()).expect("cnt_placeholder");

    let n_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4);
    const BATCH_LINES: usize = 65_536;
    let mut lines_buf: Vec<String> = Vec::with_capacity(BATCH_LINES);
    let mut total_kept: usize = 0;
    let mut total_skipped: usize = 0;
    let mut calyx_counts = [0usize; 8];
    let mut chunk_id: u64 = 0;

    loop {
        lines_buf.clear();
        for _ in 0..BATCH_LINES {
            let mut s = String::new();
            match reader.read_line(&mut s) {
                Ok(0) => break,
                Ok(_) => lines_buf.push(s),
                Err(_) => break,
            }
        }
        if lines_buf.is_empty() {
            break;
        }
        chunk_id += 1;
        let len = lines_buf.len();
        let t_cnt = n_threads.min(len);
        let per_t = (len + t_cnt - 1) / t_cnt;

        let results: Vec<(Vec<[u8; CALYX13_RECORD_BYTES]>, usize, [usize; 8])> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_cnt);
            for (tid, slice) in lines_buf.chunks(per_t.max(1)).enumerate() {
                let seed = 0x5ACC_1313_0000_0001u64
                    .wrapping_add(chunk_id.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_add((tid as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                handles.push(scope.spawn(move || {
                    let mut out_bytes: Vec<[u8; CALYX13_RECORD_BYTES]> = Vec::with_capacity(slice.len());
                    let mut skipped = 0usize;
                    let mut ccnt = [0usize; 8];
                    let mut rng_s = seed;
                    let mut legal = MoveList::new();
                    for line in slice {
                        let ln = line.trim_end_matches(&['\r', '\n'][..]);
                        let mut parts = ln.split('\t');
                        let Some(fen) = parts.next() else { skipped += 1; continue };
                        let Some(cp_s) = parts.next() else { skipped += 1; continue };
                        let best_uci = parts.next().unwrap_or("");
                        let depth: u8 = parts.next().and_then(|s| s.parse::<u8>().ok()).unwrap_or(24);
                        let Ok(cp_val) = cp_s.parse::<f32>() else { skipped += 1; continue };
                        if !cp_val.is_finite() { skipped += 1; continue; }
                        let Ok(mut pos) = Position::from_fen(fen) else { skipped += 1; continue };
                        if !is_valid_standard_position(&pos) { skipped += 1; continue; }
                        legal.clear();
                        generate_legal(&mut pos, &mut legal);
                        if legal.is_empty() { skipped += 1; continue; }
                        let best_mv = if !best_uci.is_empty() {
                            match_uci_in_list(&legal, best_uci)
                        } else {
                            None
                        };
                        let rec = CalyxRecord::from_position_with_legal(
                            &pos, &legal, cp_val, None, best_mv, depth, true, &mut rng_s,
                        );
                        ccnt[rec.stack as usize & 7] += 1;
                        out_bytes.push(rec.to_bytes());
                    }
                    (out_bytes, skipped, ccnt)
                }));
            }
            handles.into_iter().map(|h| h.join().expect("worker")).collect()
        });

        for (out_bytes, sk, cc) in results {
            total_skipped += sk;
            for b in 0..8 {
                calyx_counts[b] += cc[b];
            }
            if !out_bytes.is_empty() {
                total_kept += out_bytes.len();
                let raw = unsafe {
                    std::slice::from_raw_parts(
                        out_bytes.as_ptr() as *const u8,
                        out_bytes.len() * CALYX13_RECORD_BYTES,
                    )
                };
                w.write_all(raw).expect("write sc13 chunk");
            }
        }
    }

    w.flush().expect("flush sc13");
    drop(w);
    // Patch exact record count in header bytes [12..16]
    let mut f_patch = fs::OpenOptions::new().write(true).open(output).expect("reopen sc13");
    use std::io::Seek;
    f_patch.seek(std::io::SeekFrom::Start(12)).expect("seek header");
    f_patch.write_all(&(total_kept as u32).to_le_bytes()).expect("patch count");
    f_patch.flush().expect("flush header");

    let dt = t0.elapsed().as_secs_f64();
    let nf = (total_kept as f64).max(1.0);
    println!(
        "Rust ({} threads) packed {} Lichess-Deep 64B records (skipped {}, {:.1} MB) in {:.2}s ({:.0} pos/s) -> {}",
        n_threads,
        total_kept,
        total_skipped,
        (total_kept * CALYX13_RECORD_BYTES) as f64 / (1024.0 * 1024.0),
        dt,
        total_kept as f64 / dt.max(1e-6),
        output.display()
    );
    println!(
        "  Calyx-8 Coverage: B0={:.1}% B1={:.1}% B2={:.1}% B3={:.1}% B4={:.1}% B5={:.1}% B6={:.1}% B7={:.1}%",
        100.0 * calyx_counts[0] as f64 / nf,
        100.0 * calyx_counts[1] as f64 / nf,
        100.0 * calyx_counts[2] as f64 / nf,
        100.0 * calyx_counts[3] as f64 / nf,
        100.0 * calyx_counts[4] as f64 / nf,
        100.0 * calyx_counts[5] as f64 / nf,
        100.0 * calyx_counts[6] as f64 / nf,
        100.0 * calyx_counts[7] as f64 / nf,
    );
}

fn run_pack_calyx_pgn(input: &Path, output: &Path, max_games: usize) {
    let t0 = Instant::now();
    {
        let mut warm = Position::startpos();
        let mut wl = MoveList::new();
        generate_legal(&mut warm, &mut wl);
    }
    let pgn_text = fs::read_to_string(input).expect("read pgn");
    let games = parse_pgn_text(&pgn_text);
    let n_games = games.len().min(max_games);
    let n_threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4)
        .min(n_games.max(1));
    let per_t = (n_games + n_threads - 1) / n_threads;

    let parts: Vec<Vec<CalyxRecord>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for (tid, gslice) in games[..n_games].chunks(per_t.max(1)).enumerate() {
            handles.push(scope.spawn(move || {
                let mut recs = Vec::with_capacity(gslice.len() * 72);
                let mut rng_s = 0x5ACC_1313_0000_0002u64.wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut legal = MoveList::new();
                for g in gslice {
                    let mut pos = match &g.start_fen {
                        Some(fen) => Position::from_fen(fen).unwrap_or_else(|_| Position::startpos()),
                        None => Position::startpos(),
                    };
                    let has_any_eval = g.moves.iter().any(|&(_, ev)| ev.is_some());
                    for (ply, &(mv, ev_opt)) in g.moves.iter().enumerate() {
                        if has_any_eval && ev_opt.is_none() {
                            pos.make_move(mv);
                            continue;
                        }
                        if !is_valid_standard_position(&pos) {
                            break;
                        }
                        let ev_stm = ev_opt.unwrap_or_else(|| pos.material_balance_stm() as f32);
                        let st = pos.calyx_regime_bucket();
                        let is_rare = st == 0 || st == 1 || st == 2 || st == 5;
                        if ev_opt.is_some() && ev_stm.abs() > 650.0 && !is_rare && (ply % 4 != 0) {
                            pos.make_move(mv);
                            continue;
                        }
                        let out_stm = if pos.side_to_move == Color::White {
                            g.white_result
                        } else {
                            1.0 - g.white_result
                        };
                        legal.clear();
                        generate_legal(&mut pos, &mut legal);
                        if !legal.is_empty() {
                            recs.push(CalyxRecord::from_position_with_legal(
                                &pos, &legal, ev_stm, Some(out_stm), Some(mv), 14, false, &mut rng_s,
                            ));
                        }
                        pos.make_move(mv);
                    }
                }
                recs
            }));
        }
        handles.into_iter().map(|h| h.join().expect("pgn worker")).collect()
    });

    let all_recs: Vec<CalyxRecord> = parts.into_iter().flatten().collect();
    write_calyx13_shard(output, &all_recs).expect("write sc13");
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Rust ({} threads) packed {} PGN Calyx13 64B records ({:.1} MB) in {:.2}s ({:.0} pos/s) -> {}",
        n_threads,
        all_recs.len(),
        (all_recs.len() * CALYX13_RECORD_BYTES) as f64 / (1024.0 * 1024.0),
        dt,
        all_recs.len() as f64 / dt.max(1e-6),
        output.display()
    );
}

fn run_shuffle_calyx(output: &Path, inputs: &[PathBuf]) {
    let t0 = Instant::now();
    let mut all: Vec<[u8; CALYX13_RECORD_BYTES]> = Vec::new();
    for p in inputs {
        let chunk = read_calyx13_shard_raw(p).expect("read sc13");
        all.extend(chunk);
    }
    let n = all.len();
    let mut rng_s: u64 = 0x5ACC_1313_5A11_7777;
    for idx in (1..n).rev() {
        rng_s = rng_s.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = rng_s;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^= z >> 31;
        let sw = (z as usize) % (idx + 1);
        all.swap(idx, sw);
    }
    let f = File::create(output).expect("create shuffled sc13");
    let mut w = BufWriter::with_capacity(2 << 20, f);
    w.write_all(&CALYX13_SHARD_MAGIC).expect("magic");
    w.write_all(&1u32.to_le_bytes()).expect("ver");
    w.write_all(&(n as u32).to_le_bytes()).expect("cnt");
    let bytes = unsafe {
        std::slice::from_raw_parts(all.as_ptr() as *const u8, n * CALYX13_RECORD_BYTES)
    };
    w.write_all(bytes).expect("write body");
    w.flush().expect("flush");
    println!(
        "Shuffled {} Calyx13 64B records ({:.1} MB) in {:.2}s -> {}",
        n,
        (n * CALYX13_RECORD_BYTES) as f64 / (1024.0 * 1024.0),
        t0.elapsed().as_secs_f64(),
        output.display()
    );
}

/// Ultra-fast zero-allocation scanner for Lichess `lichess_db_eval.jsonl` lines:
/// `{"fen":"...","evals":[{"pvs":[{"cp":25,"line":"e2e4 ..."}],"knodes":...,"depth":36}, ...]}`
/// Returns `(fen, cp_stm, best_uci, depth)` for the deepest eval >= `min_depth`.
fn parse_lichess_jsonl_line(line: &str, min_depth: u8) -> Option<(&str, f32, &str, u8)> {
    let b = line.as_bytes();
    let fen_key = b"\"fen\":\"";
    let fen_pos = b.windows(fen_key.len()).position(|w| w == fen_key)? + fen_key.len();
    let fen_end = b[fen_pos..].iter().position(|&c| c == b'"')? + fen_pos;
    let fen = &line[fen_pos..fen_end];
    let is_black = fen.contains(" b ");

    // Scan each `"pvs":[` eval block to pick the highest `depth`
    let mut best_depth: u8 = 0;
    let mut best_cp_w: f32 = 0.0;
    let mut best_uci: &str = "";
    let mut found = false;

    let mut cur = fen_end;
    while cur < b.len() {
        let pvs_key = b"\"pvs\":[";
        let Some(rel) = b[cur..].windows(pvs_key.len()).position(|w| w == pvs_key) else {
            break;
        };
        let pvs_start = cur + rel + pvs_key.len();
        // Find end of this eval object (next `"pvs":[` or end of line)
        let block_end = b[pvs_start..]
            .windows(pvs_key.len())
            .position(|w| w == pvs_key)
            .map(|r| pvs_start + r)
            .unwrap_or(b.len());
        let blk = &b[pvs_start..block_end];
        let blk_s = &line[pvs_start..block_end];

        // Extract `"depth":<num>` inside this eval object
        let d_key = b"\"depth\":";
        if let Some(dp) = blk.windows(d_key.len()).position(|w| w == d_key) {
            let mut i = dp + d_key.len();
            while i < blk.len() && blk[i] == b' ' {
                i += 1;
            }
            let d_start = i;
            while i < blk.len() && blk[i].is_ascii_digit() {
                i += 1;
            }
            if let Ok(d_val) = blk_s[d_start..i].parse::<u32>() {
                let d_u8 = d_val.min(255) as u8;
                if d_u8 >= min_depth && (!found || d_u8 > best_depth) {
                    // Extract first PV's `"cp":` or `"mate":` and `"line":"<first_move>"`
                    // Restrict to first PV object `{...}`
                    let pv0_end = blk.iter().position(|&c| c == b'}').unwrap_or(blk.len());
                    let pv0 = &blk[..pv0_end];
                    let pv0_s = &blk_s[..pv0_end];

                    let cp_opt = if let Some(cp_p) = pv0.windows(5).position(|w| w == b"\"cp\":") {
                        let mut j = cp_p + 5;
                        while j < pv0.len() && pv0[j] == b' ' { j += 1; }
                        let s0 = j;
                        if j < pv0.len() && (pv0[j] == b'-' || pv0[j] == b'+') { j += 1; }
                        while j < pv0.len() && pv0[j].is_ascii_digit() { j += 1; }
                        pv0_s[s0..j].parse::<f32>().ok()
                    } else if let Some(mp) = pv0.windows(7).position(|w| w == b"\"mate\":") {
                        let mut j = mp + 7;
                        while j < pv0.len() && pv0[j] == b' ' { j += 1; }
                        let s0 = j;
                        if j < pv0.len() && (pv0[j] == b'-' || pv0[j] == b'+') { j += 1; }
                        while j < pv0.len() && pv0[j].is_ascii_digit() { j += 1; }
                        pv0_s[s0..j].parse::<i32>().ok().map(|m| if m > 0 { 2500.0 } else { -2500.0 })
                    } else {
                        None
                    };

                    if let Some(cp_w) = cp_opt {
                        let mut uci = "";
                        if let Some(lp) = pv0.windows(8).position(|w| w == b"\"line\":\"") {
                            let l0 = lp + 8;
                            let mut l1 = l0;
                            while l1 < pv0.len() && pv0[l1] != b' ' && pv0[l1] != b'"' {
                                l1 += 1;
                            }
                            uci = &pv0_s[l0..l1];
                        }
                        best_depth = d_u8;
                        best_cp_w = cp_w;
                        best_uci = uci;
                        found = true;
                    }
                }
            }
        }
        cur = block_end;
    }

    if !found {
        return None;
    }
    let cp_stm = if is_black { -best_cp_w } else { best_cp_w };
    Some((fen, cp_stm, best_uci, best_depth))
}

fn run_pack_calyx_jsonl_stdin(
    train_out: &Path,
    val_out: &Path,
    val_target: usize,
    train_target: usize,
    min_depth: u8,
) {
    let t0 = Instant::now();
    {
        let mut warm = Position::startpos();
        let mut wl = MoveList::new();
        generate_legal(&mut warm, &mut wl);
    }

    let stdin = std::io::stdin();
    let mut reader = BufReader::with_capacity(8 << 20, stdin.lock());
    let mut w_val = BufWriter::with_capacity(4 << 20, File::create(val_out).expect("create val.sc13"));
    let mut w_tr = BufWriter::with_capacity(8 << 20, File::create(train_out).expect("create train.sc13"));
    for w in [&mut w_val, &mut w_tr] {
        w.write_all(&CALYX13_SHARD_MAGIC).expect("magic");
        w.write_all(&1u32.to_le_bytes()).expect("ver");
        w.write_all(&0u32.to_le_bytes()).expect("cnt");
    }

    let n_threads = std::thread::available_parallelism().map(|v| v.get()).unwrap_or(4);
    const BATCH_LINES: usize = 65_536;
    let mut lines_buf: Vec<String> = Vec::with_capacity(BATCH_LINES);
    let mut seen_lines: usize = 0;
    let mut val_kept: usize = 0;
    let mut tr_kept: usize = 0;
    let mut next_log: usize = 500_000;
    let mut chunk_id: u64 = 0;

    while tr_kept < train_target || val_kept < val_target {
        lines_buf.clear();
        for _ in 0..BATCH_LINES {
            let mut s = String::new();
            match reader.read_line(&mut s) {
                Ok(0) => break,
                Ok(_) => lines_buf.push(s),
                Err(_) => break,
            }
        }
        if lines_buf.is_empty() {
            break;
        }
        seen_lines += lines_buf.len();
        chunk_id += 1;
        let len = lines_buf.len();
        let t_cnt = n_threads.min(len);
        let per_t = (len + t_cnt - 1) / t_cnt;

        let results: Vec<Vec<[u8; CALYX13_RECORD_BYTES]>> = std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(t_cnt);
            for (tid, slice) in lines_buf.chunks(per_t.max(1)).enumerate() {
                let seed = 0x5ACC_1414_0000_0001u64
                    .wrapping_add(chunk_id.wrapping_mul(0x9E37_79B9_7F4A_7C15))
                    .wrapping_add((tid as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9));
                handles.push(scope.spawn(move || {
                    let mut out_bytes: Vec<[u8; CALYX13_RECORD_BYTES]> = Vec::with_capacity(slice.len());
                    let mut rng_s = seed;
                    let mut legal = MoveList::new();
                    for (li, line) in slice.iter().enumerate() {
                        let Some((fen, cp_stm, best_uci, depth)) = parse_lichess_jsonl_line(line, min_depth) else {
                            continue;
                        };
                        if cp_stm.abs() > 1200.0 && ((li + tid) % 5 != 0) {
                            continue;
                        }
                        let Ok(mut pos) = Position::from_fen(fen) else { continue };
                        if !is_valid_standard_position(&pos) { continue; }
                        legal.clear();
                        generate_legal(&mut pos, &mut legal);
                        if legal.is_empty() { continue; }
                        let best_mv = if !best_uci.is_empty() {
                            match_uci_in_list(&legal, best_uci)
                        } else {
                            None
                        };
                        let rec = CalyxRecord::from_position_with_legal(
                            &pos, &legal, cp_stm, None, best_mv, depth, true, &mut rng_s,
                        );
                        out_bytes.push(rec.to_bytes());
                    }
                    out_bytes
                }));
            }
            handles.into_iter().map(|h| h.join().expect("jsonl worker")).collect()
        });

        for out_bytes in results {
            for rec_b in out_bytes {
                if val_kept < val_target {
                    w_val.write_all(&rec_b).expect("write val");
                    val_kept += 1;
                } else if tr_kept < train_target {
                    w_tr.write_all(&rec_b).expect("write tr");
                    tr_kept += 1;
                } else {
                    break;
                }
            }
        }
        if tr_kept + val_kept >= next_log {
            let dt = t0.elapsed().as_secs_f64().max(1e-3);
            println!(
                "  [Rust {}T] Streamed {} JSONL -> packed {} Deep Eval ({:.0} pos/s, {:.1}s)",
                n_threads, seen_lines, tr_kept + val_kept, (tr_kept + val_kept) as f64 / dt, dt
            );
            next_log += 500_000;
        }
    }

    w_val.flush().expect("flush val");
    w_tr.flush().expect("flush tr");
    drop(w_val);
    drop(w_tr);

    use std::io::Seek;
    for (p, cnt) in [(val_out, val_kept), (train_out, tr_kept)] {
        let mut f_p = fs::OpenOptions::new().write(true).open(p).expect("reopen sc13");
        f_p.seek(std::io::SeekFrom::Start(12)).expect("seek");
        f_p.write_all(&(cnt as u32).to_le_bytes()).expect("patch");
        f_p.flush().expect("flush");
    }
    let dt = t0.elapsed().as_secs_f64();
    println!(
        "Rust ({}T) packed train={} ({:.1} MB) + val={} ({:.1} MB) directly from Lichess JSONL in {:.2}s ({:.0} pos/s)!",
        n_threads,
        tr_kept, (tr_kept * CALYX13_RECORD_BYTES) as f64 / 1048576.0,
        val_kept, (val_kept * CALYX13_RECORD_BYTES) as f64 / 1048576.0,
        dt, (tr_kept + val_kept) as f64 / dt.max(1e-6)
    );
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 4 {
        eprintln!("Usage:");
        eprintln!("  saccadion-data pack <input.pgn> <output.sacc> [--traj]");
        eprintln!("  saccadion-data organize <input.pgn> <out_dir> [--val-pct 5] [--max-games 20000]");
        eprintln!("  saccadion-data predecode <out_cache_dir> <shard1.sacc> [shard2.sacc ...]");
        eprintln!("  saccadion-data pack-calyx-pgn <input.pgn> <output.sc13> [--max-games N]");
        eprintln!("  saccadion-data pack-calyx-tsv <input.tsv> <output.sc13>");
        eprintln!("  saccadion-data pack-calyx-jsonl-stdin <train.sc13> <val.sc13> <val_cnt> <train_cnt> [min_depth]");
        eprintln!("  saccadion-data shuffle-calyx <output.sc13> <in1.sc13> [in2.sc13 ...]");
        std::process::exit(1);
    }

    let mode = args[1].as_str();
    if mode == "predecode" {
        let out_cache = Path::new(&args[2]);
        let shards: Vec<PathBuf> = args[3..].iter().map(PathBuf::from).collect();
        run_predecode(out_cache, &shards);
        return;
    }
    if mode == "pack-calyx-jsonl-stdin" {
        let train_out = Path::new(&args[2]);
        let val_out = Path::new(&args[3]);
        let val_cnt: usize = args.get(4).and_then(|s| s.parse().ok()).unwrap_or(150_000);
        let tr_cnt: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(4_000_000);
        let min_d: u8 = args.get(6).and_then(|s| s.parse().ok()).unwrap_or(20);
        run_pack_calyx_jsonl_stdin(train_out, val_out, val_cnt, tr_cnt, min_d);
        return;
    }
    if mode == "pack-calyx-tsv" {
        run_pack_calyx_tsv(Path::new(&args[2]), Path::new(&args[3]));
        return;
    }
    if mode == "pack-calyx-pgn" {
        let mut max_g = usize::MAX;
        if args.len() >= 6 && args[4] == "--max-games" {
            max_g = args[5].parse().unwrap_or(usize::MAX);
        }
        run_pack_calyx_pgn(Path::new(&args[2]), Path::new(&args[3]), max_g);
        return;
    }
    if mode == "shuffle-calyx" {
        let out_p = Path::new(&args[2]);
        let ins: Vec<PathBuf> = args[3..].iter().map(PathBuf::from).collect();
        run_shuffle_calyx(out_p, &ins);
        return;
    }

    let input = Path::new(&args[2]);
    let pgn_text = fs::read_to_string(input).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", input.display(), e);
        std::process::exit(1);
    });
    let mut games = parse_pgn_text(&pgn_text);

    if mode == "pack" {
        let output = Path::new(&args[3]);
        let is_traj = args.iter().any(|a| a == "--traj");
        let mut all_records = Vec::new();
        for g in &games {
            let recs = game_to_sacc_records(g);
            if is_traj {
                all_records.extend(extract_trajectory_windows(&recs, 12));
            } else {
                all_records.extend(recs);
            }
        }
        write_sacc_shard(output, &all_records, is_traj).unwrap_or_else(|e| {
            eprintln!("Failed to write {}: {}", output.display(), e);
            std::process::exit(1);
        });
        println!(
            "Packed {} games -> {} records ({} KB) into {}",
            games.len(),
            all_records.len(),
            (all_records.len() * 128) / 1024,
            output.display()
        );
    } else if mode == "organize" {
        let out_dir = Path::new(&args[3]);
        fs::create_dir_all(out_dir).expect("create output shard dir");
        let mut val_pct: usize = 5;
        let mut max_games: usize = usize::MAX;
        let mut i = 4usize;
        while i < args.len() {
            match args[i].as_str() {
                "--val-pct" if i + 1 < args.len() => {
                    val_pct = args[i + 1].parse().unwrap_or(5).clamp(1, 30);
                    i += 2;
                }
                "--max-games" if i + 1 < args.len() => {
                    max_games = args[i + 1].parse().unwrap_or(usize::MAX);
                    i += 2;
                }
                _ => i += 1,
            }
        }
        if games.len() > max_games {
            games.truncate(max_games);
        }
        // Deterministic Fisher-Yates shuffle BEFORE train/val split so train and val share
        // the exact same source distribution (zero source-leakage skew!).
        let mut rng_s: u64 = 0x5ACC_AD10_2026_1337;
        for idx in (1..games.len()).rev() {
            rng_s = rng_s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let swap_i = (z as usize) % (idx + 1);
            games.swap(idx, swap_i);
        }
        let val_count = ((games.len() * val_pct) / 100).max(1).min(games.len().saturating_sub(1));
        let split_idx = games.len().saturating_sub(val_count);
        let (train_games, val_games) = games.split_at(split_idx);

        let mut train_rand = Vec::new();
        let mut train_traj = Vec::new();
        for g in train_games {
            let recs = game_to_sacc_records(g);
            train_traj.extend(extract_trajectory_windows(&recs, 12));
            train_rand.extend(recs);
        }
        let mut val_rand = Vec::new();
        for g in val_games {
            val_rand.extend(game_to_sacc_records(g));
        }

        // Write cleanly chunked 100k-record shards + held-out validation shard
        let chunk_size = 100_000usize;
        for (idx, chunk) in train_rand.chunks(chunk_size).enumerate() {
            let p = out_dir.join(format!("train_random_{:03}.sacc", idx));
            write_sacc_shard(&p, chunk, false).expect("write train_random shard");
        }
        for (idx, chunk) in train_traj.chunks(chunk_size * 12 / 10).enumerate() {
            // Keep exact multiples of 12 for K=12 trajectory windows
            let usable = (chunk.len() / 12) * 12;
            if usable > 0 {
                let p = out_dir.join(format!("train_traj_{:03}.sacc", idx));
                write_sacc_shard(&p, &chunk[..usable], true).expect("write train_traj shard");
            }
        }
        if !val_rand.is_empty() {
            let p = out_dir.join("val_random.sacc");
            write_sacc_shard(&p, &val_rand, false).expect("write val_random shard");
        }

        println!(
            "Organized {} games (train={}, val={}) -> train_pos={}, val_pos={}, traj_windows={} in {}",
            games.len(),
            train_games.len(),
            val_games.len(),
            train_rand.len(),
            val_rand.len(),
            train_traj.len() / 12,
            out_dir.display()
        );
    } else {
        eprintln!("Unknown mode: {}", mode);
        std::process::exit(1);
    }
}
