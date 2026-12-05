//! Saccadion 13 "One Calyx" search: principal-variation search over ONE evaluator.
//!
//! What changed relative to the Saccadion-12 search, and why:
//!
//! * **One evaluator at every node.** The old tree mixed four of them (the Giant Fiber reflex at
//!   ~95% of the nodes, Stream A and a StrategicTT blend on the PV, TT-cached values), so a
//!   position's value depended on how the search reached it. Here the Calyx is the only source of
//!   static value, in the main search and in quiescence alike.
//! * **The policy head is used.** Every quiet move gets a logit from the same hidden state that
//!   produces the value. It orders the quiet moves and softens the late-move reduction of moves the
//!   network likes, which is what makes the full network affordable at every node.
//! * **Proven ordering machinery is kept**, stripped of the dead biology: killers, countermove,
//!   butterfly + 1/2-ply continuation histories, capture history, and pawn / non-pawn correction
//!   history that the search trains against its own backed-up scores.
//! * **A clustered transposition table** ([`TtTable`]): four entries per cache line instead of one.
//! * **No allocations in the tree.** The per-ply PV table and the staged move buffers live in the
//!   worker, so a node costs neither heap traffic nor a stack memset.

use crate::calyx_tt::{score_from_tt, Bound, TtTable, EVAL_NONE, MATE_SCORE, MATE_THRESHOLD};
use crate::search::SearchResult;
use saccadion_chess::movegen::{
    generate_legal, generate_legal_tactical, generate_pseudo_legal, generate_pseudo_quiets, is_legal_fast,
    is_pseudo_legal,
};
use saccadion_chess::position::Position;
use saccadion_chess::types::{Color, Move, MoveList, Piece};
use saccadion_chess::Bitboard;
use saccadion_nn::{
    calyx_eval, calyx_policy_prepare, calyx_policy_score, evaluate_stream_b, CalyxEval, CalyxNet,
    CalyxStack, CalyxWork, SaccadionWeights, StreamBOutput,
};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

const MAX_PLY: usize = 128;
const INF: i32 = 32_000;
const CONT_DIM: usize = 768;
const CORR_SIZE: usize = 1 << 14;
const CORR_MASK: usize = CORR_SIZE - 1;
const TT_MOVE_SCORE: i32 = 3_000_000;

#[derive(Clone, Debug)]
pub struct CalyxSearchConfig {
    pub max_depth: i32,
    pub max_nodes: u64,
    /// Normal thinking time in ms: an iteration that starts after it only runs while the best
    /// move is still changing.
    pub soft_time_ms: u64,
    /// Wall-clock limit in ms that the search never exceeds (0 = none).
    pub hard_time_ms: u64,
    pub threads: usize,
    /// History units per policy logit in quiet-move ordering (0 disables the policy head).
    pub policy_weight: i32,
    /// Mikhail Tal WDL Sharpness (0 = pure objective, 15 = default creative sharpness, max 100).
    pub tal_aggression: i32,
}

impl Default for CalyxSearchConfig {
    fn default() -> Self {
        Self {
            max_depth: MAX_PLY as i32,
            max_nodes: u64::MAX,
            soft_time_ms: 0,
            hard_time_ms: 0,
            threads: 1,
            policy_weight: 1024,
            tal_aggression: 15,
        }
    }
}

/// Splits the remaining clock into `(soft, hard)` limits in ms for one move.
pub fn time_allocation(time_ms: u64, inc_ms: u64, moves_to_go: Option<u32>) -> (u64, u64) {
    if time_ms == 0 {
        return (0, 0);
    }
    let moves = match moves_to_go {
        Some(m) => (m as u64).clamp(4, 60),
        // With an increment the clock refills, so the engine can plan over fewer moves.
        None if inc_ms > 0 => 24,
        None => 32,
    };
    let inc_part = ((inc_ms as u128 * 3) / 4).min(time_ms as u128 / 2) as u64;
    let soft = (time_ms / moves + inc_part).clamp(1, time_ms / 2);
    let hard = (soft * 3).min(time_ms - time_ms / 4).max(soft);
    (soft, hard)
}

/// Dampens the static eval toward the 50-move draw and in dead-drawn opposite-bishop endings: the
/// Calyx sees piece placement only, so rule-dependent knowledge has to be added here.
#[inline(always)]
fn scale_endgame_eval(pos: &Position, mut eval: i32) -> i32 {
    if eval.abs() >= MATE_THRESHOLD {
        return eval;
    }
    let wb = pos.piece_bb(Color::White, Piece::Bishop);
    let bb = pos.piece_bb(Color::Black, Piece::Bishop);
    if wb.count() == 1 && bb.count() == 1 {
        let opp_color = (wb & Bitboard::LIGHT_SQUARES).non_empty() != (bb & Bitboard::LIGHT_SQUARES).non_empty();
        if opp_color {
            let majors = pos.piece_bb(Color::White, Piece::Queen)
                | pos.piece_bb(Color::Black, Piece::Queen)
                | pos.piece_bb(Color::White, Piece::Rook)
                | pos.piece_bb(Color::Black, Piece::Rook);
            if majors.is_empty() {
                let knights = pos.piece_bb(Color::White, Piece::Knight) | pos.piece_bb(Color::Black, Piece::Knight);
                eval = if knights.is_empty() { (eval * 62) / 100 } else { (eval * 82) / 100 };
            }
        }
    }
    if pos.halfmove_clock >= 30 {
        let rem = (115 - pos.halfmove_clock as i32).clamp(15, 85);
        eval = (eval * rem) / 85;
    }
    eval
}

/// A heap array of one `fill` value per ply, built without a large stack temporary.
fn per_ply<T: Clone>(fill: T) -> Box<[T; MAX_PLY]> {
    let mut v = Vec::with_capacity(MAX_PLY);
    v.resize(MAX_PLY, fill);
    match v.into_boxed_slice().try_into() {
        Ok(boxed) => boxed,
        Err(_) => unreachable!("the vector holds exactly MAX_PLY values"),
    }
}

/// Saturating history update: a value can never grow past `cap` whatever the bonus.
#[inline(always)]
fn gravity(slot: &mut i32, delta: i32, cap: i32) {
    let d = delta.clamp(-cap, cap);
    *slot += d - ((*slot * d.abs()) / cap);
}

#[inline(always)]
fn gravity_i16(slot: &mut i16, delta: i32) {
    let v = *slot as i32;
    let d = delta.clamp(-16_384, 16_384);
    *slot = (v + d - (v * d.abs()) / 16_384).clamp(-16_384, 16_384) as i16;
}

/// Per-thread search state over the shared net and transposition table.
struct Worker {
    net: Arc<CalyxNet>,
    tt: Arc<TtTable>,
    stack: CalyxStack,
    work: CalyxWork,
    /// Calyx output of the node being searched at each ply (value + policy latent).
    evals: Box<[CalyxEval]>,
    /// Staged move buffers of the node being searched at each ply: a child must never clobber
    /// the list its parent is still picking from.
    scored: Box<[[(Move, i32); 256]; MAX_PLY]>,
    bad_caps: Box<[[(Move, i32); 64]; MAX_PLY]>,
    killers: Box<[[Move; 2]; MAX_PLY]>,
    /// Countermove of the previous move, indexed by its from/to squares.
    counter: Box<[[Move; 64]; 64]>,
    history: Box<[[[i32; 64]; 64]; 2]>,
    /// Continuation histories: [piece-to of the move 1 / 2 plies ago][piece-to of this move].
    cont: [Vec<i16>; 2],
    cap_hist: Box<[[[i32; 6]; 64]; 12]>,
    corr_pawn: Vec<[i32; 2]>,
    corr_np: [Vec<[i32; 2]>; 2],
    /// Saccadion 15 Multi-Lobe γ-Lobe Online Working Memory: Continuation & Regime Correction!
    corr_cont: Vec<[i32; 2]>,
    corr_regime: Vec<[i32; 2]>,
    moved: [u16; MAX_PLY],
    prev_moves: [Move; MAX_PLY],
    static_evals: [i32; MAX_PLY],
    pv_len: [usize; MAX_PLY + 1],
    pv: Box<[[Move; MAX_PLY]; MAX_PLY]>,
    /// Root moves and their scores of the last completed iteration (orders the next one).
    root_moves: Vec<Move>,
    root_scores: Vec<i32>,
    /// Scores of the running iteration, promoted to `root_scores` when it completes.
    root_iter: Vec<i32>,
    /// A root move that finished its search above alpha in the running iteration; lets a time-
    /// aborted iteration still contribute a newly found best move.
    root_partial: Option<Move>,
    nodes: u64,
    q_nodes: u64,
    seldepth: i32,
    shared_nodes: Arc<AtomicU64>,
    flushed: u64,
    stop: Arc<AtomicBool>,
    deadline: Option<Instant>,
    clock_enabled: bool,
    max_nodes: u64,
    policy_weight: i32,
    tal_aggression: i32,
    root_color: Color,
    /// Saccadion 14 Smart Hybrid: 64-bit Active Critical Chess-Subgraph computed ONCE at root by Stream B!
    active_subgraph_mask: u64,
    aborted: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Stage {
    TtMove,
    GenTactical,
    Tactical,
    Killers,
    GenQuiets,
    Quiets,
    /// Every move was generated and verified up front (check evasions).
    All,
    Done,
}

struct Picker {
    stage: Stage,
    n_scored: usize,
    idx: usize,
    n_bad: usize,
    killer_cands: [Move; 3],
    n_killers: usize,
    killer_idx: usize,
    pinned: Bitboard,
    /// Number of legal moves when they were all generated up front.
    legal_count: usize,
}

impl Worker {
    fn new(net: Arc<CalyxNet>, tt: Arc<TtTable>, shared_nodes: Arc<AtomicU64>, stop: Arc<AtomicBool>) -> Self {
        let cfg = net.cfg;
        Self {
            net,
            tt,
            stack: CalyxStack::new(&cfg),
            work: CalyxWork::new(&cfg),
            evals: vec![CalyxEval::default(); MAX_PLY].into_boxed_slice(),
            scored: per_ply([(Move::NULL, 0); 256]),
            bad_caps: per_ply([(Move::NULL, 0); 64]),
            killers: Box::new([[Move::NULL; 2]; MAX_PLY]),
            counter: Box::new([[Move::NULL; 64]; 64]),
            history: Box::new([[[0; 64]; 64]; 2]),
            cont: [vec![0i16; CONT_DIM * CONT_DIM], vec![0i16; CONT_DIM * CONT_DIM]],
            cap_hist: Box::new([[[0; 6]; 64]; 12]),
            corr_pawn: vec![[0; 2]; CORR_SIZE],
            corr_np: [vec![[0; 2]; CORR_SIZE], vec![[0; 2]; CORR_SIZE]],
            corr_cont: vec![[0; 2]; CORR_SIZE],
            corr_regime: vec![[0; 2]; CORR_SIZE],
            moved: [u16::MAX; MAX_PLY],
            prev_moves: [Move::NULL; MAX_PLY],
            static_evals: [0; MAX_PLY],
            pv_len: [0; MAX_PLY + 1],
            pv: Box::new([[Move::NULL; MAX_PLY]; MAX_PLY]),
            root_moves: Vec::new(),
            root_scores: Vec::new(),
            root_iter: Vec::new(),
            root_partial: None,
            nodes: 0,
            q_nodes: 0,
            seldepth: 0,
            shared_nodes,
            flushed: 0,
            stop,
            deadline: None,
            clock_enabled: false,
            max_nodes: u64::MAX,
            policy_weight: 1024,
            tal_aggression: 15,
            root_color: Color::White,
            active_subgraph_mask: 0,
            aborted: false,
        }
    }

    fn clear_histories(&mut self) {
        self.killers.fill([Move::NULL; 2]);
        self.counter.fill([Move::NULL; 64]);
        self.history = Box::new([[[0; 64]; 64]; 2]);
        for c in self.cont.iter_mut() {
            c.fill(0);
        }
        self.cap_hist = Box::new([[[0; 6]; 64]; 12]);
        self.corr_pawn.fill([0; 2]);
        for c in self.corr_np.iter_mut() {
            c.fill([0; 2]);
        }
        self.corr_cont.fill([0; 2]);
        self.corr_regime.fill([0; 2]);
    }

    /// Counts a node; aborts on `stop`, the node limit or the deadline (checked every 1024 nodes).
    #[inline(always)]
    fn tick(&mut self) -> bool {
        self.nodes += 1;
        if self.nodes & 1023 == 0 {
            self.flush_nodes();
            let total = self.shared_nodes.load(Ordering::Relaxed);
            if self.stop.load(Ordering::Relaxed) || total > self.max_nodes {
                self.aborted = true;
            } else if self.clock_enabled && self.deadline.is_some_and(|dl| Instant::now() >= dl) {
                self.aborted = true;
            }
        }
        self.aborted
    }

    fn flush_nodes(&mut self) {
        let delta = self.nodes - self.flushed;
        self.shared_nodes.fetch_add(delta, Ordering::Relaxed);
        self.flushed = self.nodes;
    }

    // ---------------------------------------------------------------- evaluation

    /// The Calyx at `ply`: the only static evaluation in the engine (side-to-move frame),
    /// with optional root-color-signed Mikhail Tal WDL Sharpness in balanced positions.
    fn eval_calyx(&mut self, pos: &Position, ply: usize) -> i32 {
        calyx_eval(&mut self.stack, ply, pos, &self.net, &mut self.work, &mut self.evals[ply]);
        let cp = self.evals[ply].cp;
        if self.tal_aggression > 0 && cp.abs() <= 140 {
            let sharpness = (1.0 - self.evals[ply].wdl[1]).clamp(0.0, 1.0);
            let bonus = (sharpness * self.tal_aggression as f32 * 0.35).round() as i32;
            let sign = if pos.side_to_move == self.root_color { 1 } else { -1 };
            return cp + sign * bonus;
        }
        cp
    }

    /// Computes the policy latent of the node at `ply` (once per node, only where quiets are scored).
    /// If the node skipped static eval via TT cache or `in_check`, computes `eval_calyx` lazily on demand!
    fn ensure_policy(&mut self, pos: &Position, ply: usize) {
        if self.policy_weight != 0 && self.evals[ply].z_len == 0 {
            if self.evals[ply].h_len == 0 {
                let _ = self.eval_calyx(pos, ply);
            }
            calyx_policy_prepare(&self.net, &mut self.evals[ply]);
        }
    }

    #[inline(always)]
    fn corr_cont_idx(&self, pos: &Position, ply: usize) -> usize {
        let pm = if ply > 0 { self.moved[ply - 1] as usize } else { 0 };
        ((pm.wrapping_mul(131)) ^ (pos.pawn_hash as usize)) & CORR_MASK
    }

    #[inline(always)]
    fn corr_regime_idx(&self, pos: &Position) -> usize {
        let bkt = pos.calyx_regime_bucket() & 7;
        ((bkt << 11) | (((pos.non_pawn_hash[0] ^ pos.non_pawn_hash[1]) as usize) & 0x7FF)) & CORR_MASK
    }

    #[inline(always)]
    fn correction(&self, pos: &Position, ply: usize) -> i32 {
        let stm = pos.side_to_move.index();
        let pawn = self.corr_pawn[(pos.pawn_hash as usize) & CORR_MASK][stm];
        let np_w = self.corr_np[0][(pos.non_pawn_hash[0] as usize) & CORR_MASK][stm];
        let np_b = self.corr_np[1][(pos.non_pawn_hash[1] as usize) & CORR_MASK][stm];
        let cont = self.corr_cont[self.corr_cont_idx(pos, ply)][stm];
        let reg = self.corr_regime[self.corr_regime_idx(pos)][stm];
        ((pawn * 3 + np_w * 2 + np_b * 2 + cont * 2 + reg * 2) / 40).clamp(-180, 180)
    }

    #[inline(always)]
    fn corrected(&self, pos: &Position, ply: usize, raw: i32) -> i32 {
        scale_endgame_eval(pos, (raw + self.correction(pos, ply)).clamp(-2600, 2600))
    }

    fn update_correction(&mut self, pos: &Position, ply: usize, depth: i32, err_cp: i32) {
        let stm = pos.side_to_move.index();
        let w = (depth * depth + 2 * depth + 1).min(128);
        let target = err_cp.clamp(-256, 256) * 4;
        let cont_i = self.corr_cont_idx(pos, ply);
        let reg_i = self.corr_regime_idx(pos);
        let upd = |slot: &mut i32| {
            let v = *slot;
            *slot = (v + ((target - v) * w) / 256).clamp(-1024, 1024);
        };
        upd(&mut self.corr_pawn[(pos.pawn_hash as usize) & CORR_MASK][stm]);
        upd(&mut self.corr_np[0][(pos.non_pawn_hash[0] as usize) & CORR_MASK][stm]);
        upd(&mut self.corr_np[1][(pos.non_pawn_hash[1] as usize) & CORR_MASK][stm]);
        upd(&mut self.corr_cont[cont_i][stm]);
        upd(&mut self.corr_regime[reg_i][stm]);
    }

    // ---------------------------------------------------------------- histories

    /// Piece-to index of a move: `(side * 6 + piece) * 64 + to`, or `u16::MAX` if none.
    #[inline(always)]
    fn pc_to(pos: &Position, mv: Move) -> u16 {
        pos.piece_at(mv.from_sq())
            .map(|(c, p)| ((c.index() * 6 + p.index()) * 64 + mv.to_sq().index()) as u16)
            .unwrap_or(u16::MAX)
    }

    #[inline(always)]
    fn cont_hist(&self, ply: usize, cur: u16) -> i32 {
        if cur as usize >= CONT_DIM {
            return 0;
        }
        let mut s = 0i32;
        for k in 0..2 {
            if ply > k {
                let prev = self.moved[ply - 1 - k] as usize;
                if prev < CONT_DIM {
                    s += self.cont[k][prev * CONT_DIM + cur as usize] as i32;
                }
            }
        }
        s
    }

    fn update_cont(&mut self, ply: usize, cur: u16, delta: i32) {
        if cur as usize >= CONT_DIM {
            return;
        }
        for k in 0..2 {
            if ply > k {
                let prev = self.moved[ply - 1 - k] as usize;
                if prev < CONT_DIM {
                    gravity_i16(&mut self.cont[k][prev * CONT_DIM + cur as usize], delta);
                }
            }
        }
    }

    /// Butterfly + continuation histories + policy logit of a quiet move.
    #[inline(always)]
    fn quiet_stat(&self, pos: &Position, mv: Move, ply: usize) -> i32 {
        let mut s = self.history[pos.side_to_move.index()][mv.from_sq().index()][mv.to_sq().index()]
            + self.cont_hist(ply, Self::pc_to(pos, mv));
        if self.policy_weight != 0 && self.evals[ply].z_len != 0 {
            let mover = pos.piece_at(mv.from_sq()).map(|(_, p)| p).unwrap_or(Piece::Pawn);
            let logit = calyx_policy_score(&self.net, &self.evals[ply], pos.side_to_move, mover, mv);
            s += (logit * self.policy_weight as f32) as i32;
        }
        s
    }

    /// `(score, is a sound capture, victim type)` for captures and promotions.
    fn capture_score(&self, pos: &Position, mv: Move) -> (i32, bool, u8) {
        let mover = pos.piece_at(mv.from_sq()).map(|(_, p)| p).unwrap_or(Piece::Pawn);
        let victim = if mv.is_en_passant() {
            Piece::Pawn
        } else {
            pos.piece_at(mv.to_sq()).map(|(_, p)| p).unwrap_or(Piece::Pawn)
        };
        let (vic, atk) = (victim.cp_value(), mover.cp_value());
        let pc12 = pos.side_to_move.index() * 6 + mover.index();
        let ch = self.cap_hist[pc12][mv.to_sq().index()][victim.index()];
        let good = vic >= atk || pos.see_ge(mv, -(ch / 128).clamp(-80, 80));
        let mut score = 1_000_000 + vic * 10 - atk + ch / 16;
        if let Some(p) = mv.promotion_piece() {
            score += 20_000 + p.cp_value();
        }
        (score, good, victim.index() as u8)
    }

    /// Previous-iteration bonus of a root move: the last completed iteration's exact ordering.
    fn root_bonus(&self, is_root: bool, mv: Move) -> i32 {
        if !is_root || self.root_moves.is_empty() {
            return 0;
        }
        match self.root_moves.iter().position(|&m| m == mv) {
            // `root_scores` is empty until the first iteration completes.
            Some(i) if i < self.root_scores.len() && self.root_scores[i] > -INF / 2 => 5_000_000 + self.root_scores[i],
            _ => 0,
        }
    }

    // ---------------------------------------------------------------- move picker

    #[inline(always)]
    fn counter_move(&self, ply: usize) -> Move {
        if ply == 0 || self.prev_moves[ply - 1].is_null() {
            return Move::NULL;
        }
        let prev = self.prev_moves[ply - 1];
        self.counter[prev.from_sq().index()][prev.to_sq().index()]
    }

    #[inline(always)]
    fn select_best(&mut self, ply: usize, n_scored: usize, idx: &mut usize) -> Move {
        let buf = &mut self.scored[ply];
        let mut best_i = *idx;
        for j in *idx + 1..n_scored {
            if buf[j].1 > buf[best_i].1 {
                best_i = j;
            }
        }
        buf.swap(*idx, best_i);
        let mv = buf[*idx].0;
        *idx += 1;
        mv
    }

    /// Selects the next move of the staged picker, or `None` when the node is exhausted.
    #[allow(clippy::too_many_arguments)]
    fn pick_next(
        &mut self,
        pos: &mut Position,
        p: &mut Picker,
        ply: usize,
        tt_move: Move,
        excluded: Move,
    ) -> Option<Move> {
        loop {
            match p.stage {
                Stage::TtMove => {
                    p.stage = Stage::GenTactical;
                    if !tt_move.is_null()
                        && tt_move != excluded
                        && is_pseudo_legal(pos, tt_move)
                        && is_legal_fast(pos, tt_move, Bitboard::EMPTY, false)
                    {
                        return Some(tt_move);
                    }
                }
                Stage::GenTactical => {
                    let mut tac = MoveList::new();
                    generate_pseudo_legal(pos, &mut tac, true);
                    p.pinned = pos.pinned_pieces(pos.side_to_move);
                    p.n_scored = 0;
                    p.idx = 0;
                    p.n_bad = 0;
                    for &mv in tac.as_slice() {
                        if mv == tt_move || mv == excluded {
                            continue;
                        }
                        let (score, good, _) = self.capture_score(pos, mv);
                        let score = score + self.root_bonus(ply == 0, mv);
                        if good || !mv.is_capture() {
                            self.scored[ply][p.n_scored] = (mv, score);
                            p.n_scored += 1;
                        } else if p.n_bad < 64 {
                            self.bad_caps[ply][p.n_bad] = (mv, score);
                            p.n_bad += 1;
                        }
                    }
                    p.stage = Stage::Tactical;
                }
                Stage::Tactical => {
                    if p.idx >= p.n_scored {
                        // Killers and the countermove are tried before any other quiet move.
                        p.n_killers = 0;
                        for km in [self.killers[ply][0], self.counter_move(ply), self.killers[ply][1]] {
                            if !km.is_null()
                                && km != tt_move
                                && km != excluded
                                && !km.is_capture()
                                && !km.is_promotion()
                                && !p.killer_cands[..p.n_killers].contains(&km)
                            {
                                p.killer_cands[p.n_killers] = km;
                                p.n_killers += 1;
                            }
                        }
                        p.killer_idx = 0;
                        p.stage = Stage::Killers;
                        continue;
                    }
                    let mv = self.select_best(ply, p.n_scored, &mut p.idx);
                    if !is_legal_fast(pos, mv, p.pinned, false) {
                        continue;
                    }
                    return Some(mv);
                }
                Stage::Killers => {
                    if p.killer_idx >= p.n_killers {
                        p.stage = Stage::GenQuiets;
                        continue;
                    }
                    let km = p.killer_cands[p.killer_idx];
                    p.killer_idx += 1;
                    if is_pseudo_legal(pos, km) && is_legal_fast(pos, km, p.pinned, false) {
                        return Some(km);
                    }
                }
                Stage::GenQuiets => {
                    self.ensure_policy(pos, ply);
                    let mut qui = MoveList::new();
                    generate_pseudo_quiets(pos, &mut qui);
                    p.n_scored = 0;
                    p.idx = 0;
                    let (k0, k1, cm) = (self.killers[ply][0], self.killers[ply][1], self.counter_move(ply));
                    for &mv in qui.as_slice() {
                        if mv == tt_move
                            || mv == excluded
                            || mv == k0
                            || mv == k1
                            || mv == cm
                            || p.killer_cands[..p.n_killers].contains(&mv)
                        {
                            continue;
                        }
                        let score = self.quiet_stat(pos, mv, ply) + self.root_bonus(ply == 0, mv);
                        self.scored[ply][p.n_scored] = (mv, score);
                        p.n_scored += 1;
                    }
                    // Losing captures come after the quiet moves, the smaller loss first.
                    let n_quiets = p.n_scored;
                    for k in 0..p.n_bad {
                        if p.n_scored >= 256 {
                            break;
                        }
                        let (mv, cap_score) = self.bad_caps[ply][k];
                        let rank = (cap_score - 1_000_000) / 8 - 20_000 - n_quiets as i32;
                        self.scored[ply][p.n_scored] = (mv, rank + self.root_bonus(ply == 0, mv));
                        p.n_scored += 1;
                    }
                    p.stage = Stage::Quiets;
                }
                Stage::Quiets => {
                    if p.idx >= p.n_scored {
                        p.stage = Stage::Done;
                        continue;
                    }
                    let mv = self.select_best(ply, p.n_scored, &mut p.idx);
                    if !is_legal_fast(pos, mv, p.pinned, false) {
                        continue;
                    }
                    return Some(mv);
                }
                Stage::All => {
                    if p.idx >= p.n_scored {
                        p.stage = Stage::Done;
                        continue;
                    }
                    return Some(self.select_best(ply, p.n_scored, &mut p.idx));
                }
                Stage::Done => return None,
            }
        }
    }

    // ---------------------------------------------------------------- quiescence

    /// Quiescence on the Calyx: stand pat with the same evaluator the main search uses, then the
    /// tactical moves (every evasion when in check).
    fn qsearch(&mut self, pos: &mut Position, ply: usize, mut alpha: i32, beta: i32) -> i32 {
        if self.tick() {
            return 0;
        }
        self.q_nodes += 1;
        if ply as i32 + 1 > self.seldepth {
            self.seldepth = ply as i32 + 1;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval_calyx(pos, ply);
        }

        let orig_alpha = alpha;
        let mut tt_move = Move::NULL;
        let mut tt_static_eval = EVAL_NONE;
        if let Some(e) = self.tt.probe(pos.hash) {
            tt_move = e.mv;
            tt_static_eval = e.static_eval;
            let v = score_from_tt(e.value, ply as i32);
            match e.bound {
                Bound::Exact => return v,
                Bound::Lower if v >= beta => return v,
                Bound::Upper if v <= alpha => return v,
                _ => {}
            }
        }

        let in_check = pos.in_check();
        let mut raw_static_eval = EVAL_NONE;
        let mut best_score = -INF;
        if !in_check {
            raw_static_eval = if tt_static_eval != EVAL_NONE {
                tt_static_eval
            } else {
                self.eval_calyx(pos, ply)
            };
            best_score = self.corrected(pos, ply, raw_static_eval);
            if best_score >= beta {
                return best_score;
            }
            if best_score > alpha {
                alpha = best_score;
            }
        }

        let mut list = MoveList::new();
        let pinned = if in_check {
            generate_legal(pos, &mut list);
            if list.is_empty() {
                return -MATE_SCORE + ply as i32;
            }
            Bitboard::EMPTY
        } else {
            // Pseudo-legal captures and promotions; legality is checked after the cheap filters.
            generate_pseudo_legal(pos, &mut list, true);
            pos.pinned_pieces(pos.side_to_move)
        };

        let mut n_scored = 0usize;
        for &mv in list.as_slice() {
            let score = if mv == tt_move { TT_MOVE_SCORE } else { self.capture_score(pos, mv).0 };
            self.scored[ply][n_scored] = (mv, score);
            n_scored += 1;
        }

        let mut best_move = Move::NULL;
        let mut idx = 0usize;
        while idx < n_scored {
            let mv = self.select_best(ply, n_scored, &mut idx);
            if !in_check {
                if !is_legal_fast(pos, mv, pinned, false) {
                    continue;
                }
                if mv.is_capture() && !mv.is_promotion() {
                    let victim = if mv.is_en_passant() {
                        100
                    } else {
                        pos.piece_at(mv.to_sq()).map(|(_, p)| p.cp_value()).unwrap_or(0)
                    };
                    // Delta pruning and a light SEE filter; promotions are always searched.
                    if best_score + victim + 200 < alpha || !pos.see_ge(mv, -50) {
                        continue;
                    }
                }
            }
            let undo = pos.make_move(mv);
            self.stack.push_move(ply, mv, undo.captured, pos, &self.net);
            let score = -self.qsearch(pos, ply + 1, -beta, -alpha);
            pos.unmake_move(mv, undo);
            if self.aborted {
                return 0;
            }
            if score > best_score {
                best_score = score;
                best_move = mv;
                if score >= beta {
                    break;
                }
                if score > alpha {
                    alpha = score;
                }
            }
        }
        let bound = if best_score <= orig_alpha {
            Bound::Upper
        } else if best_score >= beta {
            Bound::Lower
        } else {
            Bound::Exact
        };
        self.tt.store(pos.hash, best_move, best_score, raw_static_eval, 0, bound, ply as i32);
        best_score
    }

    // ---------------------------------------------------------------- main search

    /// Records the line below `ply` (the child's PV is prefixed with `mv`).
    fn extend_pv(&mut self, ply: usize, mv: Move) {
        let len = self.pv_len[ply + 1].min(MAX_PLY - 1);
        let table = &mut *self.pv;
        let (below, child) = table.split_at_mut(ply + 1);
        below[ply][0] = mv;
        below[ply][1..1 + len].copy_from_slice(&child[0][..len]);
        self.pv_len[ply] = len + 1;
    }

    fn pvs(
        &mut self,
        pos: &mut Position,
        depth_in: i32,
        ply: usize,
        mut alpha: i32,
        beta: i32,
        is_pv: bool,
        cut_node: bool,
        allow_nmp: bool,
        excluded: Move,
    ) -> i32 {
        if self.tick() {
            return 0;
        }
        if ply as i32 + 1 > self.seldepth {
            self.seldepth = ply as i32 + 1;
        }
        if ply >= MAX_PLY - 1 {
            return self.eval_calyx(pos, ply);
        }
        // Draws by rule: a repetition needs at least four reversible plies of history.
        if ply > 0
            && (pos.halfmove_clock >= 100
                || pos.is_insufficient_material()
                || (pos.halfmove_clock >= 4 && pos.is_repetition()))
        {
            return 0;
        }

        let in_check = pos.in_check();
        let mut depth = depth_in + i32::from(in_check);
        if depth <= 0 {
            return self.qsearch(pos, ply, alpha, beta);
        }
        self.pv_len[ply] = 0;

        // 1. Transposition table.
        let mut tt_move = Move::NULL;
        let mut tt_value = 0;
        let mut tt_static_eval = EVAL_NONE;
        let mut tt_depth = -1;
        let mut tt_bound = Bound::None;
        if excluded.is_null() {
            if let Some(e) = self.tt.probe(pos.hash) {
                tt_move = e.mv;
                tt_value = score_from_tt(e.value, ply as i32);
                tt_static_eval = e.static_eval;
                tt_depth = e.depth;
                tt_bound = e.bound;
                if tt_depth >= depth && !is_pv {
                    match tt_bound {
                        Bound::Exact => return tt_value,
                        Bound::Lower if tt_value >= beta => return tt_value,
                        Bound::Upper if tt_value <= alpha => return tt_value,
                        _ => {}
                    }
                }
            }
        }

        // 2. Static evaluation: skip completely when in check, and reuse TT-cached static_eval
        //    to avoid redundant neural forward passes on TT-revisited nodes!
        let (raw_static_eval, mut static_eval) = if in_check {
            self.evals[ply].h_len = 0;
            self.evals[ply].z_len = 0;
            (EVAL_NONE, -INF)
        } else if tt_static_eval != EVAL_NONE {
            self.evals[ply].h_len = 0;
            self.evals[ply].z_len = 0;
            (tt_static_eval, self.corrected(pos, ply, tt_static_eval))
        } else {
            let raw = self.eval_calyx(pos, ply);
            (raw, self.corrected(pos, ply, raw))
        };
        if !in_check && tt_bound != Bound::None && tt_value.abs() < MATE_THRESHOLD - 256 {
            // A TT bound is a better estimate of the true value than the static eval.
            match tt_bound {
                Bound::Exact => static_eval = tt_value,
                Bound::Lower if tt_value > static_eval => static_eval = tt_value,
                Bound::Upper if tt_value < static_eval => static_eval = tt_value,
                _ => {}
            }
        }
        self.static_evals[ply] = static_eval;
        let improving = !in_check && ply >= 2 && self.static_evals[ply - 2] > -INF / 2 && static_eval > self.static_evals[ply - 2];

        // 3. Static cutoffs and selective search, all gated on the same static eval.
        if !is_pv && !in_check && excluded.is_null() {
            // Reverse futility pruning.
            if depth <= 6 && static_eval - (if improving { 65 } else { 90 }) * depth >= beta {
                return static_eval;
            }
            // Razoring: a hopeless shallow position drops straight into quiescence.
            let razor = match depth {
                1 => Some(300),
                2 => Some(450),
                _ => None,
            };
            if let Some(margin) = razor {
                if static_eval + margin <= alpha {
                    let v = self.qsearch(pos, ply, alpha, alpha + 1);
                    if self.aborted || v <= alpha {
                        return if self.aborted { 0 } else { v };
                    }
                }
            }
            // Null-move pruning: pass and search with a null window at reduced depth.
            let us = pos.side_to_move;
            let non_pawn = pos.color_occ[us.index()] ^ pos.piece_bb(us, Piece::Pawn) ^ pos.piece_bb(us, Piece::King);
            if allow_nmp && depth >= 3 && static_eval >= beta && non_pawn.non_empty() {
                let r = (3 + depth / 3 + ((static_eval - beta) / 215).clamp(0, 3)).min(depth - 1);
                self.moved[ply] = u16::MAX;
                self.prev_moves[ply] = Move::NULL;
                let undo = pos.make_null_move();
                self.stack.push_null_move(ply);
                let null_score = -self.pvs(pos, depth - 1 - r, ply + 1, -beta, -beta + 1, false, false, false, Move::NULL);
                pos.unmake_null_move(undo);
                if self.aborted {
                    return 0;
                }
                if null_score >= beta && null_score < MATE_THRESHOLD {
                    if depth >= 12 {
                        // Deep enough to matter: verify, so a zugzwang cannot hide behind the pass.
                        let ver = self.pvs(pos, depth - r, ply, beta - 1, beta, false, false, false, Move::NULL);
                        if self.aborted {
                            return 0;
                        }
                        if ver >= beta {
                            return ver;
                        }
                    } else {
                        return null_score;
                    }
                }
            }
            // ProbCut: a capture that crushes `beta` at reduced depth makes the cutoff very likely.
            if depth >= 5 && beta.abs() < MATE_THRESHOLD - 256 {
                let pc_beta = (beta + 190).min(MATE_THRESHOLD - 256);
                let pc_depth = depth - 4;
                if tt_depth < pc_depth || tt_value >= pc_beta {
                    let mut caps = MoveList::new();
                    generate_legal_tactical(pos, &mut caps);
                    for &cmv in caps.as_slice() {
                        if cmv == tt_move || !pos.see_ge(cmv, (pc_beta - static_eval).max(0)) {
                            continue;
                        }
                        self.moved[ply] = Self::pc_to(pos, cmv);
                        self.prev_moves[ply] = cmv;
                        let undo = pos.make_move(cmv);
                        self.stack.push_move(ply, cmv, undo.captured, pos, &self.net);
                        let mut q_s = -self.qsearch(pos, ply + 1, -pc_beta, -pc_beta + 1);
                        if q_s >= pc_beta && !self.aborted {
                            q_s = -self.pvs(pos, pc_depth, ply + 1, -pc_beta, -pc_beta + 1, false, true, true, Move::NULL);
                        }
                        pos.unmake_move(cmv, undo);
                        if self.aborted {
                            return 0;
                        }
                        if q_s >= pc_beta {
                            return pc_beta;
                        }
                    }
                }
            }
        }

        // 4. Internal iterative reduction: without a TT move there is nothing to search first.
        if depth >= 4 && tt_move.is_null() && !in_check {
            depth -= 1;
        }

        // 4b. Singular extension: is the TT move the only good move? Search without it.
        let mut tt_ext = 0;
        if depth >= 7
            && ply > 0
            && excluded.is_null()
            && !tt_move.is_null()
            && tt_depth >= depth - 3
            && matches!(tt_bound, Bound::Exact | Bound::Lower)
            && tt_value.abs() < MATE_THRESHOLD - 256
        {
            let s_beta = (tt_value - 2 * depth).max(-MATE_THRESHOLD + 256);
            let s_score = self.pvs(pos, (depth - 1) / 2, ply, s_beta - 1, s_beta, false, true, true, tt_move);
            if self.aborted {
                return 0;
            }
            if s_score < s_beta {
                tt_ext = if is_pv && s_score < s_beta - 50 { 2 } else { 1 };
            } else if s_score >= beta {
                // Without the TT move another move already reaches beta.
                return s_score;
            }
        }

        // 5. Move loop with the staged picker.
        let orig_alpha = alpha;
        let mut best_move = Move::NULL;
        let mut best_score = -INF;
        let mut move_idx = 0usize;
        let mut quiets_tried: [(Move, u16); 64] = [(Move::NULL, u16::MAX); 64];
        let mut n_quiets = 0usize;
        let mut caps_tried: [(usize, usize, usize); 32] = [(0, 0, 0); 32];
        let mut n_caps = 0usize;
        let mut picker = Picker {
            stage: Stage::TtMove,
            n_scored: 0,
            idx: 0,
            n_bad: 0,
            killer_cands: [Move::NULL; 3],
            n_killers: 0,
            killer_idx: 0,
            pinned: Bitboard::EMPTY,
            legal_count: 0,
        };
        if in_check {
            // Every evasion is legal: score them all and pick in order.
            let mut all = MoveList::new();
            generate_legal(pos, &mut all);
            if all.is_empty() {
                return -MATE_SCORE + ply as i32;
            }
            self.ensure_policy(pos, ply);
            for (i, &mv) in all.as_slice().iter().enumerate() {
                let score = if mv == tt_move {
                    TT_MOVE_SCORE
                } else if mv.is_capture() || mv.is_promotion() {
                    self.capture_score(pos, mv).0
                } else {
                    400_000 + self.quiet_stat(pos, mv, ply)
                };
                self.scored[ply][i] = (mv, score + self.root_bonus(ply == 0, mv));
            }
            picker.stage = Stage::All;
            picker.n_scored = all.len();
            picker.legal_count = all.len();
        }

        loop {
            let Some(mv) = self.pick_next(pos, &mut picker, ply, tt_move, excluded) else { break; };
            let is_cap = mv.is_capture();
            let is_promo = mv.is_promotion();
            let is_quiet = !is_cap && !is_promo;
            let cur = Self::pc_to(pos, mv);
            let cur_move_idx = move_idx;
            move_idx += 1;
            // Search statistic of the move before the position changes under it.
            let stat = if is_quiet { self.quiet_stat(pos, mv, ply) } else { 0 };
            let victim = pos.piece_at(mv.to_sq()).map(|(_, p)| p.index()).unwrap_or(0);

            // Late-move, futility and SEE pruning: never before one move was really searched.
            if !is_pv && !in_check && cur_move_idx > 0 {
                if is_quiet {
                    let lmp_limit = ((3 + depth * depth) / if improving { 1 } else { 2 }) as usize;
                    if depth <= 5 && cur_move_idx >= lmp_limit {
                        continue;
                    }
                    if depth <= 6 && static_eval + 110 * depth - if improving { 40 } else { 0 } <= alpha {
                        continue;
                    }
                } else if depth <= 4 && !is_promo && !pos.see_ge(mv, -85 * depth) {
                    continue;
                }
            }

            // Extensions: a singular TT move, or the only reply to a check.
            let ext = if mv == tt_move { tt_ext } else if in_check && picker.legal_count == 1 { 1 } else { 0 };

            if is_quiet {
                if n_quiets < 64 {
                    quiets_tried[n_quiets] = (mv, cur);
                    n_quiets += 1;
                }
            } else if is_cap && n_caps < 32 {
                caps_tried[n_caps] = ((cur / 64) as usize, mv.to_sq().index(), victim);
                n_caps += 1;
            }

            self.moved[ply] = cur;
            self.prev_moves[ply] = mv;
            let undo = pos.make_move(mv);
            self.stack.push_move(ply, mv, undo.captured, pos, &self.net);
            let gives_check = pos.in_check();
            let new_depth = depth - 1 + ext;

            let score = if cur_move_idx == 0 {
                -self.pvs(pos, new_depth, ply + 1, -beta, -alpha, is_pv, false, true, Move::NULL)
            } else {
                // Late-move reduction of quiet moves, softened for moves the histories and the
                // policy like, hardened in cut nodes and when the eval is not improving.
                let mut r = 0;
                if depth >= 3 && cur_move_idx >= 3 && is_quiet && !in_check && !gives_check {
                    let mut red = 0.40 + 0.58 * (depth as f32).ln() * (cur_move_idx as f32 + 0.6).ln();
                    if red < 0.0 {
                        red = 0.0;
                    }
                    r = red as i32;
                    if cut_node {
                        r += 1;
                    }
                    if !improving {
                        r += 1;
                    }
                    r -= (stat / 6000).clamp(-2, 2);
                    if mv == self.killers[ply][0] || mv == self.killers[ply][1] || mv == self.counter_move(ply + 1) {
                        r -= 1;
                    }
                    // Saccadion 14 Smart Hybrid: 1-cycle FlyWire 6ch X-Ray Retrograde Subgraph LMR Protection!
                    if ply <= 6 && self.active_subgraph_mask != 0 {
                        let stm_flip = if self.root_color == Color::Black { 56 } else { 0 };
                        let u_bit = 1u64 << (mv.from_sq().index() ^ stm_flip);
                        let v_bit = 1u64 << (mv.to_sq().index() ^ stm_flip);
                        if (self.active_subgraph_mask & (u_bit | v_bit)) != 0 {
                            r -= 1;
                        }
                    }
                    r = r.clamp(0, new_depth - 1);
                }
                let mut s = -self.pvs(pos, new_depth - r, ply + 1, -alpha - 1, -alpha, false, true, true, Move::NULL);
                if self.aborted {
                    pos.unmake_move(mv, undo);
                    return 0;
                }
                if s > alpha && r > 0 {
                    s = -self.pvs(pos, new_depth, ply + 1, -alpha - 1, -alpha, false, true, true, Move::NULL);
                }
                if self.aborted {
                    pos.unmake_move(mv, undo);
                    return 0;
                }
                if s > alpha && is_pv && s < beta {
                    s = -self.pvs(pos, new_depth, ply + 1, -beta, -alpha, true, false, true, Move::NULL);
                }
                s
            };
            pos.unmake_move(mv, undo);
            if self.aborted {
                return 0;
            }

            if ply == 0 {
                if let Some(i) = self.root_moves.iter().position(|&m| m == mv) {
                    self.root_iter[i] = score;
                }
            }

            if score > best_score {
                best_score = score;
                best_move = mv;
                if score > alpha {
                    alpha = score;
                    if is_pv {
                        self.extend_pv(ply, mv);
                        if ply == 0 && cur_move_idx > 0 {
                            self.root_partial = Some(mv);
                        }
                    }
                    if score >= beta {
                        let bonus = (depth * depth * 16).min(4096);
                        if is_quiet {
                            if self.killers[ply][0] != mv {
                                self.killers[ply][1] = self.killers[ply][0];
                                self.killers[ply][0] = mv;
                            }
                            if ply > 0 && !self.prev_moves[ply - 1].is_null() {
                                let prev = self.prev_moves[ply - 1];
                                self.counter[prev.from_sq().index()][prev.to_sq().index()] = mv;
                            }
                            // A late quiet move that cuts off is a big surprise: reward it more.
                            let gain = (bonus as f32 * (1.0 + (cur_move_idx as f32 * 0.16).min(1.25))) as i32;
                            let stm = pos.side_to_move.index();
                            gravity(&mut self.history[stm][mv.from_sq().index()][mv.to_sq().index()], gain, 16_384);
                            self.update_cont(ply, cur, gain);
                            for k in 0..n_quiets.saturating_sub(1) {
                                let (qm, q_cur) = quiets_tried[k];
                                let malus = -(bonus as f32 * (0.65 - (k as f32 * 0.04)).max(0.30)) as i32;
                                gravity(&mut self.history[stm][qm.from_sq().index()][qm.to_sq().index()], malus, 16_384);
                                self.update_cont(ply, q_cur, malus);
                            }
                        } else if is_cap {
                            let (pc, to, vic) = caps_tried[n_caps - 1];
                            gravity(&mut self.cap_hist[pc][to][vic], bonus, 16_384);
                            for k in 0..n_caps - 1 {
                                let (c_pc, c_to, c_vic) = caps_tried[k];
                                gravity(&mut self.cap_hist[c_pc][c_to][c_vic], -bonus / 2, 16_384);
                            }
                        }
                        break;
                    }
                }
            }
        }

        if move_idx == 0 {
            return if excluded.is_null() { if in_check { -MATE_SCORE + ply as i32 } else { 0 } } else { alpha };
        }

        // 6. Correction history: what did the search say where the Calyx was off?
        if excluded.is_null() && !in_check && depth >= 2 && best_score.abs() < MATE_THRESHOLD {
            let quiet_best = !best_move.is_capture() && !best_move.is_promotion();
            let usable = (best_score <= orig_alpha && best_score < static_eval)
                || (best_score >= beta && best_score > static_eval)
                || (best_score > orig_alpha && best_score < beta);
            if quiet_best && usable {
                self.update_correction(pos, ply, depth, best_score - raw_static_eval);
            }
        }

        // 7. Transposition table.
        if excluded.is_null() {
            let bound = if best_score <= orig_alpha {
                Bound::Upper
            } else if best_score >= beta {
                Bound::Lower
            } else {
                Bound::Exact
            };
            self.tt.store(pos.hash, best_move, best_score, raw_static_eval, depth, bound, ply as i32);
        }
        best_score
    }
}

/// The Saccadion 14 Smart Hybrid engine: One-Calyx AVX2 tree + optional Root-Only Stream B RetroGNN Cortex.
pub struct CalyxSearchEngine {
    pub net: Arc<CalyxNet>,
    /// Optional FlyWire Stream B Cortex (6ch X-Ray Retrograde GNN + CX + World Model + Noduli Blunder-Veto).
    pub cortex: Option<Arc<SaccadionWeights>>,
    tt: Arc<TtTable>,
    stop: Arc<AtomicBool>,
    shared_nodes: Arc<AtomicU64>,
    /// Persistent state of the main thread (histories, corrections, killers).
    main: Option<Box<Worker>>,
    hash_mb: usize,
}

impl CalyxSearchEngine {
    pub fn from_net(net: CalyxNet, hash_mb: usize) -> Self {
        let net = Arc::new(net);
        let tt = Arc::new(TtTable::new_mb(hash_mb));
        let shared_nodes = Arc::new(AtomicU64::new(0));
        let stop = Arc::new(AtomicBool::new(false));
        let main = Box::new(Worker::new(Arc::clone(&net), Arc::clone(&tt), Arc::clone(&shared_nodes), Arc::clone(&stop)));
        Self { net, cortex: None, tt, stop, shared_nodes, main: Some(main), hash_mb }
    }

    /// Attaches or clears the optional Root-Only Stream B Retrograde GNN + Causal Cortex (`SACCNET1`).
    pub fn set_cortex(&mut self, cortex: Option<Arc<SaccadionWeights>>) {
        self.cortex = cortex;
    }

    pub fn has_cortex(&self) -> bool {
        self.cortex.is_some()
    }

    /// Runs the full FlyWire Stream B Retrograde X-Ray GNN + CX + Noduli analysis on `pos` (for root/explain/review).
    pub fn cortex_analyze(&mut self, pos: &Position, legal: &MoveList) -> Option<StreamBOutput> {
        let cortex = self.cortex.as_ref()?.clone();
        let (root_cp, _, _, _) = self.evaluate(pos);
        let mbon_summary = vec![0.0f32; cortex.cfg.mbon_dim];
        Some(evaluate_stream_b(
            pos,
            legal,
            &cortex,
            &mbon_summary,
            root_cp as f32,
            None,
            0.25,
            0.50,
            false,
        ))
    }

    /// Builds the engine from loaded weights; fails unless they are a One-Calyx (`SACCALY1`) net.
    pub fn new(weights: &saccadion_nn::weights::SaccadionWeights, hash_mb: usize) -> Result<Self, String> {
        match &weights.calyx {
            Some(net) => Ok(Self::from_net(net.clone(), hash_mb)),
            None => Err("Saccadion 13 needs a SACCALY1 (One Calyx) net".to_string()),
        }
    }

    pub fn resize_tt(&mut self, hash_mb: usize) {
        self.hash_mb = hash_mb;
        self.tt = Arc::new(TtTable::new_mb(hash_mb));
        if let Some(m) = self.main.as_mut() {
            m.tt = Arc::clone(&self.tt);
        }
    }

    pub fn hash_mb(&self) -> usize {
        self.hash_mb
    }

    pub fn new_game(&mut self) {
        self.tt.clear();
        if let Some(m) = self.main.as_mut() {
            m.clear_histories();
        }
    }

    /// Asks the running search to stop; it returns the best move found so far.
    pub fn stop(&self) {
        self.stop.store(true, Ordering::Relaxed);
    }

    /// The flag `stop` raises, for callers that drive the search from another thread.
    pub fn stop_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.stop)
    }

    pub fn hashfull(&self) -> i32 {
        self.tt.hashfull()
    }

    /// Static Calyx evaluation of a position: `(centipawns, [win, draw, loss], active KCs, stack)`,
    /// all from the side to move.
    pub fn evaluate(&mut self, pos: &Position) -> (i32, [f32; 3], usize, usize) {
        let m = self.main.as_mut().expect("main worker");
        m.stack.reset_root(pos, &m.net);
        calyx_eval(&mut m.stack, 0, pos, &m.net, &mut m.work, &mut m.evals[0]);
        (m.evals[0].cp, m.evals[0].wdl, m.evals[0].active, m.evals[0].stack)
    }

    /// Policy logits of the legal moves of a position, best first (diagnostics and tests).
    pub fn policy(&mut self, pos: &Position, moves: &[Move]) -> Vec<(Move, f32)> {
        let m = self.main.as_mut().expect("main worker");
        m.stack.reset_root(pos, &m.net);
        calyx_eval(&mut m.stack, 0, pos, &m.net, &mut m.work, &mut m.evals[0]);
        calyx_policy_prepare(&m.net, &mut m.evals[0]);
        let mut out: Vec<(Move, f32)> = moves
            .iter()
            .map(|&mv| {
                let mover = pos.piece_at(mv.from_sq()).map(|(_, p)| p).unwrap_or(Piece::Pawn);
                (mv, calyx_policy_score(&m.net, &m.evals[0], pos.side_to_move, mover, mv))
            })
            .collect();
        out.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        out
    }

    /// Iterative deepening with aspiration windows, Lazy-SMP helpers and clock control.
    pub fn search<F>(&mut self, pos: &mut Position, cfg: &CalyxSearchConfig, mut on_info: F) -> SearchResult
    where
        F: FnMut(&SearchResult),
    {
        let start = Instant::now();
        let mut root_list = MoveList::new();
        generate_legal(pos, &mut root_list);
        if root_list.is_empty() {
            return SearchResult::default();
        }
        let mut root_moves: Vec<Move> = root_list.as_slice().to_vec();
        let mut result = SearchResult::default();
        if root_moves.len() == 1 {
            result.best_move = root_moves[0];
            result.depth = 1;
            result.nodes = 1;
            result.pv = vec![root_moves[0]];
            result.elapsed_ms = start.elapsed().as_millis() as u64;
            return result;
        }

        // Saccadion 14 Smart Hybrid Root Cortex Deliberation (ONCE at ply 0; 0 ns inside tree!):
        // Computes 6-ch X-Ray Retrograde Subgraph + PFL3 Policy + Noduli Blunder-Veto + PFL2 Urgency!
        let mut root_subgraph_mask: u64 = 0;
        let mut dyn_tal_agg = cfg.tal_aggression;
        if let Some(cortex) = self.cortex.as_ref().cloned() {
            if cfg.max_depth >= 4 {
                let (root_cp, _, _, _) = self.evaluate(pos);
                let mbon_summary = vec![0.0f32; cortex.cfg.mbon_dim];
                let sb = evaluate_stream_b(
                    pos,
                    &root_list,
                    &cortex,
                    &mbon_summary,
                    root_cp as f32,
                    None,
                    0.25,
                    0.50,
                    false,
                );
                root_subgraph_mask = sb.active_subgraph_mask;
                if sb.pfl2_sharpness > 0.55 && dyn_tal_agg > 0 {
                    dyn_tal_agg = (dyn_tal_agg + ((sb.pfl2_sharpness - 0.50) * 20.0) as i32).min(100);
                }
                // Order root moves by PFL3 Policy + Noduli Blunder-Veto (creative winners first, blunders last!)
                if !sb.policy_moves.is_empty() {
                    let mut scored: Vec<(Move, f32)> = root_moves
                        .iter()
                        .map(|&mv| {
                            let s = sb
                                .policy_moves
                                .iter()
                                .find(|pm| pm.mv == mv)
                                .map(|pm| {
                                    let blunder_pen = if pm.expected_delta_cp < -120.0 {
                                        pm.expected_delta_cp * 0.02
                                    } else {
                                        0.0
                                    };
                                    pm.logit + blunder_pen
                                })
                                .unwrap_or(-10.0);
                            (mv, s)
                        })
                        .collect();
                    scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
                    root_moves = scored.into_iter().map(|(m, _)| m).collect();
                }
            }
        }

        self.stop.store(false, Ordering::Relaxed);
        self.tt.new_search();
        self.shared_nodes.store(0, Ordering::Relaxed);
        let mut main = self.main.take().expect("main worker");
        // Yesterday's refutations are only half as relevant today.
        for c in 0..2 {
            for f in 0..64 {
                for t in 0..64 {
                    main.history[c][f][t] /= 2;
                }
            }
        }
        main.nodes = 0;
        main.q_nodes = 0;
        main.flushed = 0;
        main.aborted = false;
        main.max_nodes = cfg.max_nodes;
        main.policy_weight = cfg.policy_weight;
        main.tal_aggression = dyn_tal_agg;
        main.root_color = pos.side_to_move;
        main.active_subgraph_mask = root_subgraph_mask;
        main.moved.fill(u16::MAX);
        main.prev_moves.fill(Move::NULL);
        main.pv_len.fill(0);
        main.stack.reset_root(pos, &main.net);
        main.root_moves = root_moves.clone();
        main.root_iter = vec![-INF; root_moves.len()];

        let hard_deadline = (cfg.hard_time_ms > 0).then(|| start + Duration::from_millis(cfg.hard_time_ms));
        let n_helpers = if cfg.max_depth > 2 { cfg.threads.saturating_sub(1).min(63) } else { 0 };

        let (mut best_move, mut best_score, mut best_pv) = (root_moves[0], 0i32, vec![root_moves[0]]);
        let (mut completed, mut stable, mut last_iter_ms) = (0i32, 0u32, 0u64);

        std::thread::scope(|scope| {
            for tid in 1..=n_helpers {
                let net = Arc::clone(&main.net);
                let tt = Arc::clone(&self.tt);
                let shared = Arc::clone(&self.shared_nodes);
                let stop = Arc::clone(&self.stop);
                let mut pos_h = pos.clone();
                let max_nodes = cfg.max_nodes;
                let tal_agg = dyn_tal_agg;
                let root_col = pos.side_to_move;
                let sub_mask = root_subgraph_mask;
                scope.spawn(move || {
                    let mut worker = Worker::new(net, tt, shared, stop);
                    worker.max_nodes = max_nodes;
                    worker.tal_aggression = tal_agg;
                    worker.root_color = root_col;
                    worker.active_subgraph_mask = sub_mask;
                    worker.stack.reset_root(&pos_h, &worker.net);
                    // Helpers start at different depths so their results complement the main thread.
                    let mut d = 1 + (tid & 1) as i32;
                    while d <= cfg.max_depth && !worker.aborted {
                        let _ = worker.pvs(&mut pos_h, d, 0, -INF, INF, true, false, true, Move::NULL);
                        d += 1;
                    }
                    worker.flush_nodes();
                });
            }

            for depth in 1..=cfg.max_depth {
                let elapsed_ms = start.elapsed().as_millis() as u64;
                let (soft, hard) = (cfg.soft_time_ms, cfg.hard_time_ms);
                if depth > 1 && completed > 0 {
                    // The soft limit is the normal budget; past it only an unstable best move goes on.
                    if soft > 0 && elapsed_ms >= soft && (stable >= 2 || hard == 0 || elapsed_ms >= hard) {
                        break;
                    }
                    // A best move unchanged for several iterations is not worth more clock.
                    if soft > 0 && stable >= 4 && depth >= 8 && elapsed_ms * 2 >= soft {
                        break;
                    }
                    // The next iteration rarely fits: search time about doubles per ply.
                    if hard > 0 && elapsed_ms > 5 && elapsed_ms + last_iter_ms.saturating_mul(2) > hard {
                        break;
                    }
                }
                main.clock_enabled = depth > 1;
                main.deadline = if main.clock_enabled { hard_deadline } else { None };
                main.root_partial = None;
                main.root_iter.fill(-INF);

                let (mut alpha, mut beta) = if depth >= 4 && best_score.abs() < MATE_THRESHOLD - 100 {
                    (best_score - 20, best_score + 20)
                } else {
                    (-INF, INF)
                };
                let mut delta = 20i32;
                let iter_start = start.elapsed().as_millis() as u64;
                let score = loop {
                    let s = main.pvs(pos, depth, 0, alpha, beta, true, false, true, Move::NULL);
                    if main.aborted {
                        break s;
                    }
                    if s <= alpha {
                        alpha = (alpha - delta).max(-INF);
                        delta += delta / 2 + 1;
                    } else if s >= beta {
                        beta = (beta + delta).min(INF);
                        delta += delta / 2 + 1;
                    } else {
                        break s;
                    }
                };

                if main.aborted {
                    // Keep the deeper result if its new best move finished its own search.
                    if let Some(m) = main.root_partial {
                        if m != best_move {
                            best_move = m;
                            best_pv = vec![m];
                        }
                    }
                    break;
                }

                completed = depth;
                best_score = score;
                let pv: Vec<Move> = main.pv[0][..main.pv_len[0]].to_vec();
                if let Some(&m) = pv.first() {
                    if m == best_move {
                        stable += 1;
                    } else {
                        stable = 0;
                    }
                    best_move = m;
                    best_pv = pv;
                }
                main.root_scores = main.root_iter.clone();

                main.flush_nodes();
                let snap = SearchResult {
                    best_move,
                    score_cp: best_score,
                    depth: completed,
                    nodes: self.shared_nodes.load(Ordering::Relaxed),
                    q_nodes: main.q_nodes,
                    elapsed_ms: start.elapsed().as_millis() as u64,
                    pv: best_pv.clone(),
                    seldepth: main.seldepth,
                    hashfull: self.tt.hashfull(),
                    ..SearchResult::default()
                };
                on_info(&snap);
                last_iter_ms = snap.elapsed_ms.saturating_sub(iter_start);
                if best_score.abs() > MATE_THRESHOLD - 64 {
                    break;
                }
            }
            self.stop.store(true, Ordering::Relaxed);
        });

        main.flush_nodes();
        self.main = Some(main);
        SearchResult {
            best_move,
            score_cp: best_score,
            depth: completed,
            nodes: self.shared_nodes.load(Ordering::Relaxed),
            q_nodes: self.main.as_ref().map_or(0, |m| m.q_nodes),
            elapsed_ms: start.elapsed().as_millis() as u64,
            pv: best_pv,
            seldepth: self.main.as_ref().map_or(0, |m| m.seldepth),
            hashfull: self.tt.hashfull(),
            ..SearchResult::default()
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use saccadion_nn::CalyxConfig;

    fn engine() -> CalyxSearchEngine {
        CalyxSearchEngine::from_net(CalyxNet::init_random(CalyxConfig::TINY, 77), 8)
    }

    fn timed(depth: i32, threads: usize) -> CalyxSearchConfig {
        CalyxSearchConfig { max_depth: depth, threads, ..CalyxSearchConfig::default() }
    }

    #[test]
    fn finds_mate_in_one_and_two() {
        let mut e = engine();
        let mut pos = Position::from_fen("r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4").unwrap();
        let r1 = e.search(&mut pos, &timed(4, 1), |_| {});
        assert_eq!(r1.best_move.to_uci(), "h5f7", "Qxf7# must be found, score {}", r1.score_cp);
        assert!(r1.score_cp > MATE_THRESHOLD);

        e.new_game();
        let mut pos = Position::from_fen("3r2k1/5ppp/8/8/8/8/5PPP/3RR1K1 w - - 0 1").unwrap();
        let r2 = e.search(&mut pos, &timed(6, 1), |_| {});
        assert!(r2.score_cp > MATE_THRESHOLD, "mate in 2 not found, got {}", r2.score_cp);
        assert!(
            r2.best_move.to_uci() == "e1e8" || r2.best_move.to_uci() == "d1d8" || r2.best_move.to_uci() == "e1d8" || r2.best_move.to_uci() == "d1e8",
            "unexpected move {}",
            r2.best_move.to_uci()
        );
    }

    #[test]
    fn startpos_search_is_consistent_and_restores_the_root() {
        let mut e = engine();
        let fen = saccadion_chess::position::STARTPOS_FEN.to_string();
        let mut pos = Position::startpos();
        let mut infos = 0usize;
        let r = e.search(&mut pos, &timed(7, 2), |_| infos += 1);
        assert_eq!(pos.to_fen(), fen, "the search must leave the root position untouched");
        assert_eq!(r.depth, 7);
        assert!(r.nodes > 1000);
        assert!(infos >= 6);
        // The PV must be a legal line.
        let mut p = Position::startpos();
        for &mv in &r.pv {
            let mut legal = MoveList::new();
            generate_legal(&mut p, &mut legal);
            assert!(legal.as_slice().contains(&mv), "illegal PV move {}", mv.to_uci());
            p.make_move(mv);
        }
        assert_eq!(r.pv[0], r.best_move);
        assert!(r.seldepth >= r.depth);
        assert!(r.hashfull > 0, "the TT must be used");
        let (_, wdl, active, stack) = e.evaluate(&pos);
        assert!(active > 0 && stack < 8 && (wdl.iter().sum::<f32>() - 1.0).abs() < 1e-3);
    }

    #[test]
    fn clock_and_stop_are_honoured() {
        let mut e = engine();
        let cfg = CalyxSearchConfig { soft_time_ms: 40, hard_time_ms: 150, max_depth: 40, ..CalyxSearchConfig::default() };
        let mut pos = Position::startpos();
        // The first move generation of the process builds the magic-bitboard tables (~0.4 s):
        // warm up so that one-time cost is not attributed to the search.
        e.search(&mut pos, &timed(1, 1), |_| {});
        let t = Instant::now();
        let r = e.search(&mut pos, &cfg, |_| {});
        let ms = t.elapsed().as_millis() as u64;
        assert!(!r.best_move.is_null());
        assert!(ms < 700, "hard limit overshoot: {ms} ms");
        assert!(r.depth >= 2);

        // A node limit aborts the search and still yields a move.
        let cfg = CalyxSearchConfig { max_nodes: 3000, ..CalyxSearchConfig::default() };
        let r = e.search(&mut pos, &cfg, |_| {});
        assert!(!r.best_move.is_null());
        assert!(r.nodes >= 3000 && r.nodes < 3000 + 20_000, "node limit ignored: {}", r.nodes);

        // An external stop request ends the search early.
        let cfg = CalyxSearchConfig { max_depth: 30, ..CalyxSearchConfig::default() };
        let stop_flag = Arc::clone(&e.stop);
        let t = Instant::now();
        std::thread::scope(|s| {
            s.spawn(|| {
                std::thread::sleep(Duration::from_millis(60));
                stop_flag.store(true, Ordering::Relaxed);
            });
            let r = e.search(&mut pos, &cfg, |_| {});
            assert!(!r.best_move.is_null());
        });
        assert!(t.elapsed().as_millis() < 2500, "stop request was not honoured");
    }

    #[test]
    fn time_allocation_keeps_the_clock_safe() {
        assert_eq!(time_allocation(0, 0, None), (0, 0));
        let (soft, hard) = time_allocation(60_000, 0, None);
        assert!(soft > 1000 && soft < 3000 && hard == soft * 3, "{soft} {hard}");
        let (soft, hard) = time_allocation(300, 0, None);
        assert!(hard <= 300, "must never plan past the remaining time: {hard}");
        let (s1, _) = time_allocation(10_000, 1000, None);
        let (s2, _) = time_allocation(10_000, 1000, Some(5));
        assert!(s2 > s1, "fewer moves to go means more time per move");
        assert!(soft >= 1);
    }
}
