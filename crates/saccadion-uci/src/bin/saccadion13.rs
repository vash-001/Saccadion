//! Saccadion 13 UCI binary: the One-Calyx engine.
//!
//! The search runs on its own thread, so the command loop keeps answering while the engine
//! thinks: `stop` aborts the search (which still reports the best move found), `isready` is
//! answered at once, and the position is never touched by the searching thread.

use saccadion_chess::movegen::{generate_legal, parse_uci_move};
use saccadion_chess::position::Position;
use saccadion_chess::types::{Color, Move, MoveList, Square};
use saccadion_data::calyx_pack::{write_calyx13_shard, CalyxRecord};
use saccadion_data::pgn::parse_pgn_text;
use saccadion_nn::weights::SaccadionWeights;
use saccadion_nn::{CalyxConfig, CalyxNet};
use saccadion_search::{time_allocation, CalyxSearchConfig, CalyxSearchEngine, MATE_SCORE, MATE_THRESHOLD};
use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::Instant;

const NAME: &str = "Saccadion 16.0 (One-Calyx v2 + FlyWire RetroGNN Hybrid)";
const AUTHOR: &str = "Saccadion Research Team";

static OUT: OnceLock<Mutex<()>> = OnceLock::new();

/// Every line the engine prints goes through one lock: the command loop and the search thread
/// share stdout.
fn send(line: impl AsRef<str>) {
    let lock = OUT.get_or_init(|| Mutex::new(()));
    let _guard = lock.lock().unwrap_or_else(|p| p.into_inner());
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{}", line.as_ref());
    let _ = out.flush();
}

fn format_score(score: i32) -> String {
    if score > MATE_THRESHOLD {
        let plies = (MATE_SCORE - score).max(1);
        format!("mate {}", (plies + 1) / 2)
    } else if score < -MATE_THRESHOLD {
        let plies = (MATE_SCORE + score).max(1);
        format!("mate -{}", (plies + 1) / 2)
    } else {
        format!("cp {score}")
    }
}

fn default_threads() -> usize {
    std::thread::available_parallelism().map(|n| n.get().clamp(1, 4)).unwrap_or(1)
}

fn load_engine(path: &Path, hash_mb: usize) -> Result<CalyxSearchEngine, String> {
    let weights = SaccadionWeights::load_saccnet(path).map_err(|e| format!("{}: {e}", path.display()))?;
    CalyxSearchEngine::new(&weights, hash_mb)
}

/// `saccadion13.saccnet` (or the file named in `SACCALYX_WEIGHTS`) next to the binary or in the
/// working directory; without any net the engine runs a tiny random one so that it still works.
fn load_default_engine(hash_mb: usize) -> (CalyxSearchEngine, Option<PathBuf>) {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("SACCALYX_WEIGHTS") {
        candidates.push(PathBuf::from(p));
    }
    if let Some(dir) = std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.to_path_buf())) {
        for name in ["saccadion13.saccnet", "calyx.saccnet"] {
            candidates.push(dir.join(name));
        }
    }
    for name in ["saccadion13.saccnet", "calyx.saccnet"] {
        candidates.push(PathBuf::from(name));
    }
    for c in &candidates {
        if c.is_file() {
            match load_engine(c, hash_mb) {
                Ok(e) => return (e, Some(c.clone())),
                Err(e) => send(format!("info string {e}")),
            }
        }
    }
    (CalyxSearchEngine::from_net(CalyxNet::init_random(CalyxConfig::TINY, 1), hash_mb), None)
}

fn describe(engine: &CalyxSearchEngine) -> String {
    let c = engine.net.cfg;
    format!(
        "One-Calyx net: N={} KCs, M={} MBONs, H={}, {} stacks, policy rank {}",
        c.acc_dim, c.mbon_dim, c.h2_dim, c.stacks, c.policy_rank
    )
}

struct App {
    engine: Option<CalyxSearchEngine>,
    /// Set while the engine is inside the search thread; the handle returns it.
    searching: Arc<AtomicBool>,
    stop_flag: Option<Arc<AtomicBool>>,
    handle: Option<JoinHandle<CalyxSearchEngine>>,
    pos: Position,
    hash_mb: usize,
    threads: usize,
    policy_weight: i32,
    tal_aggression: i32,
    weights: Option<PathBuf>,
}

impl App {
    fn new() -> Self {
        let hash_mb = 64;
        let (engine, weights) = load_default_engine(hash_mb);
        Self {
            engine: Some(engine),
            searching: Arc::new(AtomicBool::new(false)),
            stop_flag: None,
            handle: None,
            pos: Position::startpos(),
            hash_mb,
            threads: default_threads(),
            policy_weight: 1024,
            tal_aggression: 15,
            weights,
        }
    }

    /// Stops a running search and takes the engine back from its thread.
    fn settle(&mut self, stop: bool) {
        if let Some(flag) = &self.stop_flag {
            if stop {
                flag.store(true, Ordering::Relaxed);
            }
        }
        if let Some(h) = self.handle.take() {
            match h.join() {
                Ok(engine) => self.engine = Some(engine),
                Err(e) => std::panic::resume_unwind(e),
            }
        }
        self.stop_flag = None;
        self.searching.store(false, Ordering::Relaxed);
    }

    fn uci(&self) {
        send(format!("id name {NAME}"));
        send(format!("id author {AUTHOR}"));
        send("option name Hash type spin default 64 min 1 max 4096");
        send(format!("option name Threads type spin default {} min 1 max 64", default_threads()));
        send("option name PolicyWeight type spin default 1024 min 0 max 4096");
        send("option name TalAggression type spin default 15 min 0 max 100");
        send("option name WeightsPath type string default <empty>");
        send("option name CortexPath type string default <empty>");
        send("option name ClearHash type button");
        send("uciok");
    }

    fn set_position(&mut self, tokens: &[&str]) {
        self.settle(true);
        let mut idx = 1usize;
        let mut pos = None;
        if idx < tokens.len() && tokens[idx] == "startpos" {
            pos = Some(Position::startpos());
            idx += 1;
        } else if idx < tokens.len() && tokens[idx] == "fen" {
            idx += 1;
            let mut fen = Vec::new();
            while idx < tokens.len() && tokens[idx] != "moves" {
                fen.push(tokens[idx]);
                idx += 1;
            }
            match Position::from_fen(&fen.join(" ")) {
                Ok(p) => pos = Some(p),
                Err(e) => {
                    send(format!("info string invalid fen: {e}"));
                    return;
                }
            }
        }
        if let Some(mut p) = pos {
            if idx < tokens.len() && tokens[idx] == "moves" {
                for &m in &tokens[idx + 1..] {
                    match parse_uci_move(&mut p, m) {
                        Some(mv) => {
                            p.make_move(mv);
                        }
                        None => {
                            send(format!("info string illegal move {m} ignored"));
                            break;
                        }
                    }
                }
            }
            self.pos = p;
        }
    }

    fn set_option(&mut self, tokens: &[&str]) {
        self.settle(true);
        let Some(name_pos) = tokens.iter().position(|&t| t == "name") else { return };
        let value_pos = tokens.iter().position(|&t| t == "value");
        let name = match value_pos {
            Some(vp) => tokens[name_pos + 1..vp].join(" "),
            None => tokens[name_pos + 1..].join(" "),
        };
        let value = value_pos.map(|vp| tokens[vp + 1..].join(" ")).unwrap_or_default();
        match name.to_ascii_lowercase().as_str() {
            "hash" => {
                if let Ok(mb) = value.parse::<usize>() {
                    self.hash_mb = mb.clamp(1, 4096);
                    if let Some(e) = self.engine.as_mut() {
                        e.resize_tt(self.hash_mb);
                    }
                }
            }
            "threads" => {
                if let Ok(t) = value.parse::<usize>() {
                    self.threads = t.clamp(1, 64);
                }
            }
            "policyweight" => {
                if let Ok(w) = value.parse::<i32>() {
                    self.policy_weight = w.clamp(0, 4096);
                }
            }
            "talaggression" => {
                if let Ok(t) = value.parse::<i32>() {
                    self.tal_aggression = t.clamp(0, 100);
                }
            }
            "clearhash" => {
                if let Some(e) = self.engine.as_mut() {
                    e.new_game();
                }
            }
            "weightspath" if !value.is_empty() => match load_engine(Path::new(&value), self.hash_mb) {
                Ok(mut e) => {
                    if let Some(old) = self.engine.as_ref() {
                        e.set_cortex(old.cortex.clone());
                    }
                    send(format!("info string loaded {} ({})", value, describe(&e)));
                    self.weights = Some(PathBuf::from(&value));
                    self.engine = Some(e);
                }
                Err(e) => send(format!("info string {e}")),
            },
            "cortexpath" if !value.is_empty() => match SaccadionWeights::load_saccnet(Path::new(&value)) {
                Ok(w) => {
                    if let Some(e) = self.engine.as_mut() {
                        e.set_cortex(Some(Arc::new(w)));
                        send(format!("info string loaded FlyWire Stream-B RetroGNN Cortex from {value}"));
                    }
                }
                Err(err) => send(format!("info string cortex load failed: {err}")),
            },
            _ => {}
        }
    }

    fn go(&mut self, tokens: &[&str]) {
        self.settle(true);
        let Some(engine) = self.engine.take() else { return };
        let mut cfg = CalyxSearchConfig {
            threads: self.threads,
            policy_weight: self.policy_weight,
            tal_aggression: self.tal_aggression,
            ..Default::default()
        };
        let (mut time, mut inc, mut moves_to_go, mut movetime) = (0u64, 0u64, None, 0u64);
        let mut i = 1usize;
        let num = |i: &mut usize| -> Option<u64> {
            let v = tokens.get(*i + 1).and_then(|s| s.parse().ok());
            *i += 2;
            v
        };
        while i < tokens.len() {
            match tokens[i] {
                "depth" => cfg.max_depth = num(&mut i).unwrap_or(1).clamp(1, 128) as i32,
                "nodes" => cfg.max_nodes = num(&mut i).unwrap_or(u64::MAX),
                "movetime" => movetime = num(&mut i).unwrap_or(0),
                "wtime" => {
                    let v = num(&mut i).unwrap_or(0);
                    if self.pos.side_to_move == saccadion_chess::types::Color::White {
                        time = v;
                    }
                }
                "btime" => {
                    let v = num(&mut i).unwrap_or(0);
                    if self.pos.side_to_move == saccadion_chess::types::Color::Black {
                        time = v;
                    }
                }
                "winc" => {
                    let v = num(&mut i).unwrap_or(0);
                    if self.pos.side_to_move == saccadion_chess::types::Color::White {
                        inc = v;
                    }
                }
                "binc" => {
                    let v = num(&mut i).unwrap_or(0);
                    if self.pos.side_to_move == saccadion_chess::types::Color::Black {
                        inc = v;
                    }
                }
                "movestogo" => moves_to_go = num(&mut i).map(|v| v as u32),
                _ => i += 1,
            }
        }
        if movetime > 0 {
            cfg.soft_time_ms = movetime;
            cfg.hard_time_ms = movetime;
        } else if time > 0 {
            let (soft, hard) = time_allocation(time, inc, moves_to_go);
            cfg.soft_time_ms = soft;
            cfg.hard_time_ms = hard;
        }

        let stop_flag = engine.stop_flag();
        self.stop_flag = Some(Arc::clone(&stop_flag));
        self.searching.store(true, Ordering::Relaxed);
        let searching = Arc::clone(&self.searching);
        let mut pos = self.pos.clone();
        let mut legal = MoveList::new();
        generate_legal(&mut pos, &mut legal);
        let has_moves = !legal.is_empty();
        self.handle = Some(std::thread::spawn(move || {
            let mut engine = engine;
            if has_moves {
                let r = engine.search(&mut pos, &cfg, |info| {
                    let nps = if info.elapsed_ms > 0 { info.nodes * 1000 / info.elapsed_ms } else { info.nodes };
                    let pv: Vec<String> = info.pv.iter().map(|m| m.to_uci()).collect();
                    send(format!(
                        "info depth {} seldepth {} score {} nodes {} nps {} time {} hashfull {} pv {}",
                        info.depth, info.seldepth, format_score(info.score_cp), info.nodes, nps, info.elapsed_ms, info.hashfull, pv.join(" ")
                    ));
                });
                if !r.best_move.is_null() {
                    send(format!("bestmove {}", r.best_move.to_uci()));
                } else {
                    send("bestmove 0000");
                }
            } else {
                send("bestmove 0000");
            }
            searching.store(false, Ordering::Relaxed);
            engine
        }));
    }

    fn eval(&mut self) {
        self.settle(true);
        let Some(engine) = self.engine.as_mut() else { return };
        let mut legal = MoveList::new();
        generate_legal(&mut self.pos, &mut legal);
        let (cp, wdl, active, stack) = engine.evaluate(&self.pos);
        send(format!(
            "eval cp {cp} wdl {:.3} {:.3} {:.3} | active KCs {active} | stack {stack} | {} {}",
            wdl[0], wdl[1], wdl[2], describe(engine), self.pos.to_fen()
        ));
        let top = engine.policy(&self.pos, legal.as_slice());
        let shown: Vec<String> = top.iter().take(8).map(|(m, l)| format!("{} {l:+.2}", m.to_uci())).collect();
        send(format!("policy {}", shown.join(" ")));
    }

    fn explain(&mut self) {
        self.settle(true);
        let Some(engine) = self.engine.as_mut() else { return };
        let mut legal = MoveList::new();
        generate_legal(&mut self.pos, &mut legal);
        let (cp, wdl, active, stack) = engine.evaluate(&self.pos);
        let stack_names = ["PawnK", "Minor", "Rook", "NoQueen", "QEnd", "Sacrifice/Asym", "OpenQ", "Closed"];
        send(format!(
            "=== SACCADION 14 HYBRID EXPLAIN | FEN: {} ===",
            self.pos.to_fen()
        ));
        send(format!(
            "  One-Calyx : cp={cp:+} | WDL=[W:{:.1}% D:{:.1}% L:{:.1}%] | ActiveKC={active} | Stack=B{stack}({})",
            wdl[0] * 100.0, wdl[1] * 100.0, wdl[2] * 100.0, stack_names[stack.min(7)]
        ));
        if let Some(sb) = engine.cortex_analyze(&self.pos, &legal) {
            let flip = if self.pos.side_to_move == Color::Black { 56 } else { 0 };
            let mut sqs: Vec<(usize, f32)> = sb.retro_goal_saliency.iter().copied().enumerate().collect();
            sqs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            let top_sqs: Vec<String> = sqs
                .iter()
                .take(5)
                .map(|(sq, val)| format!("{}({:.0}%)", Square::new((sq ^ flip) as u8), val * 100.0))
                .collect();
            let sp = sb.strategic_pressure;
            send(format!(
                "  RetroGNN  : DeepCP={:+.0} | PFL2-Urgency={:.0}% | SubgraphSquares={}",
                sb.deep_cp, sb.pfl2_sharpness * 100.0, sb.active_subgraph_mask.count_ones()
            ));
            send(format!("  GoalSqs   : {}", top_sqs.join("  ")));
            send(format!(
                "  Pressure  : MobCollapse={:.2} | Entropy={:.2} | KingPress={:.2} | Space={:.2} | Prophylaxis={:.2}",
                sp[0], sp[1], sp[2], sp[3], sp[4]
            ));
            let top_m: Vec<String> = sb
                .policy_moves
                .iter()
                .take(5)
                .map(|pm| {
                    let tag = if pm.expected_delta_cp < -140.0 {
                        " [?? BLUNDER]"
                    } else if pm.prob > 0.25 && !self.pos.see_ge(pm.mv, 0) {
                        " [!! BRILLIANT?]"
                    } else {
                        ""
                    };
                    format!("{}({:.0}%,Nod={:+.0}cp){}", pm.mv.to_uci(), pm.prob * 100.0, pm.expected_delta_cp, tag)
                })
                .collect();
            send(format!("  CortexPol : {}", top_m.join(" | ")));
        } else {
            send("  RetroGNN  : (no Stream-B Cortex loaded; pass --cortex <saccadion_v12.saccnet> for full GNN causality)");
        }
    }

    fn review_pgn(&mut self, pgn_path: &Path, depth: i32) {
        self.settle(true);
        let text = match std::fs::read_to_string(pgn_path) {
            Ok(t) => t,
            Err(e) => {
                send(format!("review error: {e}"));
                return;
            }
        };
        let games = parse_pgn_text(&text);
        if games.is_empty() {
            send("review: no games found in PGN");
            return;
        }
        let g = &games[0];
        let mut pos = match &g.start_fen {
            Some(f) => Position::from_fen(f).unwrap_or_else(|_| Position::startpos()),
            None => Position::startpos(),
        };
        send(format!("=== SACCADION 14 CAUSAL GAME REVIEW ({} plies, depth {}) ===", g.moves.len(), depth));
        let (mut n_bril, mut n_great, mut n_blun, mut n_mist) = (0usize, 0usize, 0usize, 0usize);
        for (ply, &(played, _)) in g.moves.iter().enumerate() {
            let cfg = CalyxSearchConfig {
                max_depth: depth,
                threads: self.threads,
                policy_weight: self.policy_weight,
                tal_aggression: 0,
                ..Default::default()
            };
            let (best_res, cortex_opt) = {
                let Some(engine) = self.engine.as_mut() else { return };
                let mut pos_s = pos.clone();
                let r = engine.search(&mut pos_s, &cfg, |_| {});
                let mut leg = MoveList::new();
                generate_legal(&mut pos_s, &mut leg);
                let cx = engine.cortex_analyze(&pos, &leg);
                (r, cx)
            };
            let is_sac = !pos.see_ge(played, -120);
            let undo = pos.make_move(played);
            let after_cp = {
                let Some(engine) = self.engine.as_mut() else { return };
                let mut pos_a = pos.clone();
                let ra = engine.search(&mut pos_a, &CalyxSearchConfig { max_depth: (depth - 1).max(4), ..cfg }, |_| {});
                -ra.score_cp
            };
            let drop = best_res.score_cp - after_cp;
            let move_no = ply / 2 + 1;
            let side_s = if ply % 2 == 0 { "W" } else { "B" };
            let tag = if played == best_res.best_move && is_sac && after_cp >= 80 {
                n_bril += 1;
                "!! BRILLIANT"
            } else if drop >= 180 {
                n_blun += 1;
                "?? BLUNDER"
            } else if drop >= 90 {
                n_mist += 1;
                "?  MISTAKE"
            } else if played == best_res.best_move && best_res.score_cp >= 120 {
                n_great += 1;
                "!  GREAT"
            } else {
                ""
            };
            if !tag.is_empty() {
                let mut why = String::new();
                if let Some(sb) = cortex_opt {
                    let flip = if ply % 2 == 1 { 56 } else { 0 };
                    let mut sqs: Vec<(usize, f32)> = sb.retro_goal_saliency.iter().copied().enumerate().collect();
                    sqs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    let sq_s: Vec<String> = sqs.iter().take(3).map(|(sq, _)| format!("{}", Square::new((sq ^ flip) as u8))).collect();
                    why = format!(
                        " | RetroTargets=[{}] KingPress={:.2} Proph={:.2} Urgency={:.0}%",
                        sq_s.join(","), sb.strategic_pressure[2], sb.strategic_pressure[4], sb.pfl2_sharpness * 100.0
                    );
                }
                send(format!(
                    "  {move_no:3}.{side_s} {:5} [{tag:12}] best={:5} ({:+} -> {:+} cp, drop={drop:+}){why}",
                    played.to_uci(), best_res.best_move.to_uci(), best_res.score_cp, after_cp
                ));
            }
            let _ = undo;
        }
        send(format!(
            "=== SUMMARY: Brilliant(!!)={n_bril} | Great(!)={n_great} | Mistake(?)={n_mist} | Blunder(??)={n_blun} ==="
        ));
    }

    fn parity_fen(&mut self, fen: &str) {
        self.settle(true);
        let Some(engine) = self.engine.as_mut() else { return };
        let mut pos = match Position::from_fen(fen) {
            Ok(p) => p,
            Err(e) => {
                send(format!("{{\"error\":\"{e}\"}}"));
                return;
            }
        };
        let mut legal = MoveList::new();
        generate_legal(&mut pos, &mut legal);
        let (cp, wdl, active, stack) = engine.evaluate(&pos);
        let mut pol = engine.policy(&pos, legal.as_slice());
        pol.sort_by(|a, b| a.0.to_uci().cmp(&b.0.to_uci()));
        let pol_json: Vec<String> = pol
            .iter()
            .map(|(m, l)| format!("[\"{}\",{:.6}]", m.to_uci(), l))
            .collect();
        send(format!(
            "{{\"fen\":\"{}\",\"stack\":{},\"active\":{},\"cp\":{},\"wdl\":[{:.6},{:.6},{:.6}],\"policy\":[{}]}}",
            fen,
            stack,
            active,
            cp,
            wdl[0],
            wdl[1],
            wdl[2],
            pol_json.join(",")
        ));
    }

    fn bench(&mut self, depth: i32) {
        self.settle(true);
        let fens = [
            saccadion_chess::position::STARTPOS_FEN,
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "3r2k1/5ppp/8/8/8/8/5PPP/3RR1K1 w - - 0 1",
        ];
        let mut nodes = 0u64;
        let mut best = Vec::new();
        let t = Instant::now();
        for fen in fens {
            let mut pos = match Position::from_fen(fen) {
                Ok(p) => p,
                Err(e) => {
                    send(format!("info string bench fen: {e}"));
                    continue;
                }
            };
            let cfg = CalyxSearchConfig { max_depth: depth, threads: 1, policy_weight: self.policy_weight, ..Default::default() };
            let r = match self.engine.as_mut() {
                Some(e) => e.search(&mut pos, &cfg, |_| {}),
                None => return,
            };
            nodes += r.nodes;
            best.push(format!("{}: {}", fen.split(' ').next().unwrap_or(fen), r.best_move.to_uci()));
        }
        let secs = t.elapsed().as_secs_f64().max(1e-9);
        send(format!(
            "bench depth {} nodes {nodes} nps {:.0} time {:.3} moves [{}]",
            depth,
            nodes as f64 / secs,
            secs,
            best.join(", ")
        ));
    }
}

fn run_selfplay_cli(net: Arc<CalyxNet>, out_path: &Path, total_games: usize, nodes_per_move: u64, threads: usize) {
    let t0 = Instant::now();
    // Warm up magic bitboards once before spawning workers
    {
        let mut p = Position::startpos();
        let mut l = MoveList::new();
        generate_legal(&mut p, &mut l);
    }
    let n_threads = threads.max(1).min(total_games.max(1));
    let done_games = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let w_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let d_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let l_cnt = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let all_parts: Vec<Vec<CalyxRecord>> = std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(n_threads);
        for tid in 0..n_threads {
            let net_c = Arc::clone(&net);
            let done_c = Arc::clone(&done_games);
            let wc = Arc::clone(&w_cnt);
            let dc = Arc::clone(&d_cnt);
            let lc = Arc::clone(&l_cnt);
            let my_games = total_games / n_threads + usize::from(tid < (total_games % n_threads));
            handles.push(scope.spawn(move || {
                let mut engine = CalyxSearchEngine::from_net((*net_c).clone(), 16);
                let mut rng: u64 = 0x5ACC_1616_1234_5678u64.wrapping_add((tid as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                let mut next_u64 = || -> u64 {
                    rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                    let mut z = rng;
                    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                    z ^ (z >> 31)
                };
                let mut out_recs: Vec<CalyxRecord> = Vec::with_capacity(my_games * 75);
                let mut legal = MoveList::new();

                for _ in 0..my_games {
                    engine.new_game();
                    // Generate balanced 8-ply random opening battleground
                    let mut pos = Position::startpos();
                    for _attempt in 0..8 {
                        pos = Position::startpos();
                        let mut ok = true;
                        for _ in 0..8 {
                            legal.clear();
                            generate_legal(&mut pos, &mut legal);
                            if legal.is_empty() {
                                ok = false;
                                break;
                            }
                            let mv = legal.as_slice()[(next_u64() as usize) % legal.len()];
                            pos.make_move(mv);
                        }
                        if ok {
                            let (ev_cp, _, _, _) = engine.evaluate(&pos);
                            if ev_cp.abs() <= 400 {
                                break;
                            }
                        }
                    }

                    let mut traj: Vec<(Position, f32, Move, [Move; 3], u8)> = Vec::with_capacity(120);
                    let mut white_res: f32 = 0.5;
                    let mut win_streak_w = 0u32;
                    let mut win_streak_b = 0u32;

                    for ply in 0..220usize {
                        legal.clear();
                        generate_legal(&mut pos, &mut legal);
                        if legal.is_empty() {
                            if pos.in_check() {
                                white_res = if pos.side_to_move == Color::White { 0.0 } else { 1.0 };
                            } else {
                                white_res = 0.5;
                            }
                            break;
                        }
                        if pos.halfmove_clock >= 100 || pos.is_repetition() {
                            white_res = 0.5;
                            break;
                        }
                        let cfg = CalyxSearchConfig {
                            max_depth: 18,
                            max_nodes: nodes_per_move,
                            threads: 1,
                            policy_weight: 1024,
                            tal_aggression: 20,
                            ..Default::default()
                        };
                        let res = engine.search(&mut pos, &cfg, |_| {});
                        if res.best_move.is_null() {
                            break;
                        }
                        let cp_stm = res.score_cp.clamp(-2500, 2500);
                        let cp_w = if pos.side_to_move == Color::White { cp_stm } else { -cp_stm };
                        if ply >= 40 && cp_w >= 900 {
                            win_streak_w += 1;
                            win_streak_b = 0;
                            if win_streak_w >= 5 {
                                white_res = 1.0;
                                break;
                            }
                        } else if ply >= 40 && cp_w <= -900 {
                            win_streak_b += 1;
                            win_streak_w = 0;
                            if win_streak_b >= 5 {
                                white_res = 0.0;
                                break;
                            }
                        } else {
                            win_streak_w = 0;
                            win_streak_b = 0;
                        }

                        // Extract TOP-3 hardest rival moves via policy ranking (Hard-Negative Policy!)
                        let ranked = engine.policy(&pos, legal.as_slice());
                        let mut hard_negs = [Move::NULL; 3];
                        let mut hi = 0usize;
                        for (rmv, _) in ranked {
                            if rmv != res.best_move {
                                hard_negs[hi] = rmv;
                                hi += 1;
                                if hi >= 3 {
                                    break;
                                }
                            }
                        }

                        if cp_stm.abs() <= 1400 || (ply % 4 == 0) {
                            traj.push((pos.clone(), cp_stm as f32, res.best_move, hard_negs, res.depth.clamp(1, 255) as u8));
                        }
                        pos.make_move(res.best_move);
                    }

                    if white_res > 0.75 {
                        wc.fetch_add(1, Ordering::Relaxed);
                    } else if white_res < 0.25 {
                        lc.fetch_add(1, Ordering::Relaxed);
                    } else {
                        dc.fetch_add(1, Ordering::Relaxed);
                    }

                    for (p_rec, cp_s, bmv, hnegs, dp) in traj {
                        let out_stm = if p_rec.side_to_move == Color::White { white_res } else { 1.0 - white_res };
                        out_recs.push(CalyxRecord::from_selfplay_hard_negs(&p_rec, cp_s, out_stm, bmv, &hnegs, dp));
                    }

                    let g_done = done_c.fetch_add(1, Ordering::Relaxed) + 1;
                    if g_done == 1 || g_done % 20 == 0 || g_done == total_games {
                        let dt = t0.elapsed().as_secs_f64().max(1e-3);
                        let gps = g_done as f64 / dt;
                        let eta_m = ((total_games - g_done) as f64 / gps.max(1e-6)) / 60.0;
                        send(format!(
                            "  [SelfPlay {}T] games={}/{} ({:.1}%) | W/D/L={}/{}/{} | {:.2} g/s | elapsed={:.0}s | ETA={:.1}m",
                            n_threads, g_done, total_games,
                            100.0 * g_done as f64 / total_games.max(1) as f64,
                            wc.load(Ordering::Relaxed), dc.load(Ordering::Relaxed), lc.load(Ordering::Relaxed),
                            gps, dt, eta_m
                        ));
                    }
                }
                out_recs
            }));
        }
        handles.into_iter().map(|h| h.join().expect("selfplay worker")).collect()
    });

    let all_recs: Vec<CalyxRecord> = all_parts.into_iter().flatten().collect();
    write_calyx13_shard(out_path, &all_recs).expect("write selfplay sc13");
    let dt = t0.elapsed().as_secs_f64();
    send(format!(
        "SelfPlay COMPLETE: {} games -> {} Hard-Negative 64B records ({:.1} MB) in {:.1}s ({:.0} pos/s) -> {}",
        total_games,
        all_recs.len(),
        (all_recs.len() * 64) as f64 / 1048576.0,
        dt,
        all_recs.len() as f64 / dt.max(1e-6),
        out_path.display()
    ));
}

fn warm_up(app: &mut App) {
    // The first move generation of the process builds the magic-bitboard tables; do it before a
    // clock is running.
    let mut pos = Position::startpos();
    let mut list = MoveList::new();
    generate_legal(&mut pos, &mut list);
    let cfg = CalyxSearchConfig { max_depth: 2, threads: 1, ..Default::default() };
    if let Some(e) = app.engine.as_mut() {
        let _ = e.search(&mut pos, &cfg, |_| {});
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut app = App::new();
    if let Some(idx) = args.iter().position(|a| a == "--weights" || a == "-w") {
        if let Some(p) = args.get(idx + 1) {
            match load_engine(Path::new(p), app.hash_mb) {
                Ok(e) => {
                    app.weights = Some(PathBuf::from(p));
                    app.engine = Some(e);
                }
                Err(err) => {
                    eprintln!("{err}");
                    std::process::exit(1);
                }
            }
        }
    }
    if let Some(idx) = args.iter().position(|a| a == "--cortex" || a == "-c") {
        if let Some(p) = args.get(idx + 1) {
            match SaccadionWeights::load_saccnet(Path::new(p)) {
                Ok(w) => {
                    if let Some(e) = app.engine.as_mut() {
                        e.set_cortex(Some(Arc::new(w)));
                    }
                }
                Err(err) => eprintln!("warning: could not load cortex {p}: {err}"),
            }
        }
    }
    if let Some(s_idx) = args.iter().position(|a| a == "selfplay") {
        let mut out_p = PathBuf::from("selfplay.sc13");
        let mut games = 1000usize;
        let mut nodes = 5000u64;
        let mut threads = default_threads();
        let mut i = s_idx + 1;
        while i < args.len() {
            match args[i].as_str() {
                "--out" | "-o" if i + 1 < args.len() => { out_p = PathBuf::from(&args[i + 1]); i += 2; }
                "--games" | "-g" if i + 1 < args.len() => { games = args[i + 1].parse().unwrap_or(1000); i += 2; }
                "--nodes" | "-n" if i + 1 < args.len() => { nodes = args[i + 1].parse().unwrap_or(5000); i += 2; }
                "--threads" | "-t" if i + 1 < args.len() => { threads = args[i + 1].parse().unwrap_or(default_threads()); i += 2; }
                _ => i += 1,
            }
        }
        if let Some(e) = app.engine.as_ref() {
            run_selfplay_cli(Arc::clone(&e.net), &out_p, games, nodes, threads);
        }
        return;
    }
    if let Some(r_idx) = args.iter().position(|a| a == "review") {
        if let Some(pgn_p) = args.get(r_idx + 1) {
            let depth = args.get(r_idx + 2).and_then(|s| s.parse().ok()).unwrap_or(10);
            warm_up(&mut app);
            app.review_pgn(Path::new(pgn_p), depth);
            return;
        }
    }
    if let Some(e_idx) = args.iter().position(|a| a == "explain") {
        if let Some(fen) = args.get(e_idx + 1) {
            if let Ok(p) = Position::from_fen(fen) {
                app.pos = p;
            }
        }
        warm_up(&mut app);
        app.explain();
        return;
    }
    if let Some(p_idx) = args.iter().position(|a| a == "parity") {
        let fens: Vec<String> = args[p_idx + 1..].to_vec();
        if fens.is_empty() {
            app.parity_fen(saccadion_chess::position::STARTPOS_FEN);
        } else {
            for fen in &fens {
                app.parity_fen(fen);
            }
        }
        return;
    }
    if args.first().map(String::as_str) == Some("bench") {
        let depth = args.get(1).and_then(|s| s.parse().ok()).unwrap_or(9);
        warm_up(&mut app);
        send(format!("info string {}", app.engine.as_ref().map(describe).unwrap_or_default()));
        app.bench(depth);
        return;
    }

    let stdin = std::io::stdin();
    for line in stdin.lock().lines() {
        let line = match line {
            Ok(l) => l,
            Err(_) => break,
        };
        let tokens: Vec<&str> = line.split_whitespace().collect();
        if tokens.is_empty() {
            continue;
        }
        match tokens[0] {
            "uci" => {
                app.uci();
                if let Some(e) = app.engine.as_ref() {
                    send(format!("info string {}", describe(e)));
                    match &app.weights {
                        Some(p) => send(format!("info string weights {}", p.display())),
                        None => send("info string no SACCALY1 net found: running a tiny random net"),
                    }
                }
            }
            "isready" => {
                if !app.searching.load(Ordering::Relaxed) {
                    warm_up(&mut app);
                }
                send("readyok");
            }
            "ucinewgame" => {
                app.settle(true);
                app.pos = Position::startpos();
                if let Some(e) = app.engine.as_mut() {
                    e.new_game();
                }
            }
            "setoption" => app.set_option(&tokens),
            "position" => app.set_position(&tokens),
            "go" => app.go(&tokens),
            "stop" => app.settle(true),
            "eval" => app.eval(),
            "explain" => app.explain(),
            "bench" => {
                let depth = tokens.get(1).and_then(|s| s.parse().ok()).unwrap_or(9);
                app.bench(depth);
            }
            "quit" | "exit" => {
                app.settle(true);
                break;
            }
            _ => {}
        }
    }
    app.settle(true);
}
