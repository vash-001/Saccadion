//! Clustered transposition table of the Calyx search.
//!
//! A cluster is one 64-byte cache line holding four 16-byte entries (`key ^ data`, `data`), so a
//! probe touches exactly one line and four positions sharing an index no longer evict each other
//! (the Saccadion-12 table had a single slot per index). Access is lock-free: the data word is
//! written before the key word, so a reader that interleaves with a writer sees a key mismatch and
//! simply misses instead of acting on torn data.

use saccadion_chess::types::Move;
use std::sync::atomic::{AtomicU64, AtomicU8, Ordering};

pub const MATE_SCORE: i32 = 30_000;
pub const MATE_THRESHOLD: i32 = 29_000;
pub const EVAL_NONE: i32 = i16::MIN as i32;

const CLUSTER: usize = 4;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Bound {
    None = 0,
    Exact = 1,
    Lower = 2,
    Upper = 3,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TtEntry {
    pub mv: Move,
    /// Score in the stored position's side-to-move frame, mate distances made relative to ply 0.
    pub value: i32,
    /// Cached raw static evaluation (side-to-move frame), or `EVAL_NONE` if unavailable.
    pub static_eval: i32,
    pub depth: i32,
    pub bound: Bound,
}

#[inline(always)]
fn score_to_tt(score: i32, ply: i32) -> i32 {
    if score > MATE_THRESHOLD {
        score + ply
    } else if score < -MATE_THRESHOLD {
        score - ply
    } else {
        score
    }
}

#[inline(always)]
pub fn score_from_tt(score: i32, ply: i32) -> i32 {
    if score > MATE_THRESHOLD {
        score - ply
    } else if score < -MATE_THRESHOLD {
        score + ply
    } else {
        score
    }
}

// data word: move 0..16 | value 16..32 | depth 32..40 | bound 40..42 | generation 42..48 | static_eval 48..64.
#[inline(always)]
fn pack(mv: Move, value: i32, static_eval: i32, depth: i32, bound: Bound, generation: u8) -> u64 {
    let value = value.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as u16 as u64;
    let se = if static_eval == EVAL_NONE {
        i16::MIN as u16 as u64
    } else {
        static_eval.clamp(i16::MIN as i32 + 1, i16::MAX as i32) as u16 as u64
    };
    (mv.0 as u64)
        | (value << 16)
        | (((depth as i8) as u8 as u64) << 32)
        | ((bound as u64) << 40)
        | (((generation & 0x3F) as u64) << 42)
        | (se << 48)
}

#[inline(always)]
fn unpack(value: u64) -> TtEntry {
    TtEntry {
        mv: Move((value & 0xFFFF) as u16),
        value: ((value >> 16) & 0xFFFF) as u16 as i16 as i32,
        static_eval: ((value >> 48) & 0xFFFF) as u16 as i16 as i32,
        depth: ((value >> 32) & 0xFF) as u8 as i8 as i32,
        bound: match (value >> 40) & 0x3 {
            1 => Bound::Exact,
            2 => Bound::Lower,
            _ => Bound::Upper,
        },
    }
}

struct Slot {
    key_xor: AtomicU64,
    data: AtomicU64,
}

pub struct TtTable {
    slots: Vec<Slot>,
    cluster_mask: usize,
    generation: AtomicU8,
}

impl TtTable {
    /// Allocates at most `mb` megabytes (cluster count rounded down to a power of two).
    pub fn new_mb(mb: usize) -> Self {
        let wanted = (mb.max(1) * 1024 * 1024 / 64).max(16);
        let clusters = 1usize << (usize::BITS - 1 - wanted.leading_zeros());
        let slots = (0..clusters * CLUSTER)
            .map(|_| Slot { key_xor: AtomicU64::new(0), data: AtomicU64::new(0) })
            .collect();
        Self { slots, cluster_mask: clusters - 1, generation: AtomicU8::new(0) }
    }

    pub fn clear(&self) {
        self.generation.store(0, Ordering::Relaxed);
        for s in &self.slots {
            s.data.store(0, Ordering::Relaxed);
            s.key_xor.store(0, Ordering::Relaxed);
        }
    }

    /// Starts a new search: entries of earlier generations become replacement candidates.
    #[inline(always)]
    pub fn new_search(&self) {
        self.generation.fetch_add(1, Ordering::Relaxed);
    }

    /// Permillage of used entries, estimated over at most 1000 clusters.
    pub fn hashfull(&self) -> i32 {
        let step = ((self.cluster_mask + 1) / 1000).max(1);
        let (mut used, mut clusters, mut c) = (0usize, 0usize, 0usize);
        while c <= self.cluster_mask && clusters < 1000 {
            for i in 0..CLUSTER {
                let s = &self.slots[c * CLUSTER + i];
                let data = s.data.load(Ordering::Relaxed);
                let key_xor = s.key_xor.load(Ordering::Relaxed);
                if data != 0 && (key_xor ^ data) != 0 {
                    used += 1;
                }
            }
            clusters += 1;
            c += step;
        }
        (used * 1000 / (clusters.max(1) * CLUSTER)) as i32
    }

    #[inline(always)]
    fn cluster(&self, key: u64) -> usize {
        (key as usize & self.cluster_mask) * CLUSTER
    }

    pub fn probe(&self, key: u64) -> Option<TtEntry> {
        let base = self.cluster(key);
        for i in 0..CLUSTER {
            let s = &self.slots[base + i];
            let data = s.data.load(Ordering::Relaxed);
            let key_xor = s.key_xor.load(Ordering::Relaxed);
            if data != 0 && (key_xor ^ data) == key {
                return Some(unpack(data));
            }
        }
        None
    }

    /// Stores an entry. The victim is the entry of the same position, else an empty slot, else the
    /// one with the least `depth - 6 * age` (shallowest and oldest go first).
    pub fn store(&self, key: u64, mv: Move, score: i32, static_eval: i32, depth: i32, bound: Bound, ply: i32) {
        if bound == Bound::None {
            return;
        }
        let generation = self.generation.load(Ordering::Relaxed);
        let base = self.cluster(key);
        let mut victim = base;
        let mut victim_rank = i32::MAX;
        for i in 0..CLUSTER {
            let s = &self.slots[base + i];
            let data = s.data.load(Ordering::Relaxed);
            let key_xor = s.key_xor.load(Ordering::Relaxed);
            if data == 0 && key_xor == 0 {
                victim = base + i;
                break;
            }
            if (key_xor ^ data) == key {
                victim = base + i;
                break;
            }
            let age = (generation.wrapping_sub(((data >> 42) & 0x3F) as u8)) & 0x3F;
            let rank = unpack(data).depth - 6 * age as i32;
            if rank < victim_rank {
                victim_rank = rank;
                victim = base + i;
            }
        }
        let s = &self.slots[victim];
        let data = pack(mv, score_to_tt(score, ply), static_eval, depth, bound, generation);
        s.data.store(data, Ordering::Relaxed);
        s.key_xor.store(key ^ data, Ordering::Relaxed);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use saccadion_chess::types::{MoveFlags, Square};

    fn key(i: u64) -> u64 {
        (i + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)
    }

    #[test]
    fn store_probe_roundtrip_and_clusters() {
        let tt = TtTable::new_mb(1);
        let cluster_base = (key(7) as usize & tt.cluster_mask) * CLUSTER;
        // Five keys landing in one cluster: four must coexist, the fifth replaces the shallowest.
        let mut mates: Vec<u64> = (0..100_000u64).map(key).filter(|k| tt.cluster(*k) == cluster_base).collect();
        mates.truncate(5);
        assert_eq!(mates.len(), 5);
        for (i, &k) in mates.iter().enumerate() {
            let mv = Move::new(Square::new(i as u8), Square::new(8), MoveFlags::Quiet);
            tt.store(k, mv, 10 * i as i32, 15 * i as i32, 3 + i as i32, Bound::Lower, 2);
        }
        // The first store had depth 3, the shallowest: it is the one that got replaced.
        assert!(tt.probe(mates[0]).is_none(), "the shallowest entry is the victim");
        for (i, &k) in mates.iter().enumerate().skip(1) {
            let e = tt.probe(k).unwrap();
            assert_eq!(e.value, 10 * i as i32);
            assert_eq!(e.static_eval, 15 * i as i32);
            assert_eq!(e.depth, 3 + i as i32);
            assert_eq!(e.bound, Bound::Lower);
            assert_eq!(e.mv.from_sq().0, i as u8);
        }
        assert!(tt.probe(key(424_242)).is_none());
        // Fill many clusters and estimate the load.
        for i in 0..4000u64 {
            tt.store(key(i), Move::NULL, i as i32, EVAL_NONE, 5, Bound::Upper, 0);
        }
        let full = tt.hashfull();
        assert!(full > 30 && full < 300, "hashfull {full}");
    }

    #[test]
    fn mate_scores_are_ply_relative_and_newest_wins() {
        let tt = TtTable::new_mb(1);
        let k = key(99);
        tt.store(k, Move::NULL, MATE_SCORE - 7, 120, 9, Bound::Exact, 4);
        let e = tt.probe(k).unwrap();
        assert_eq!(score_from_tt(e.value, 4), MATE_SCORE - 7);
        assert_eq!(score_from_tt(e.value, 6), MATE_SCORE - 9);
        assert_eq!(e.static_eval, 120);
        assert_eq!(e.bound, Bound::Exact);
        tt.store(k, Move::NULL, -35, EVAL_NONE, 2, Bound::Upper, 0);
        let e = tt.probe(k).unwrap();
        assert_eq!((e.value, e.static_eval, e.depth, e.bound), (-35, EVAL_NONE, 2, Bound::Upper));
    }
}
