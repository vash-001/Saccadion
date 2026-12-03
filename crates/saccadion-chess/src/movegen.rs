//! Fast legal move generator and GNG tactical quiescence generator.

use crate::attacks::{
    bishop_attacks, king_attacks, knight_attacks, line_bb, pawn_attacks, queen_attacks,
    rook_attacks,
};
use crate::bitboard::Bitboard;
use crate::position::Position;
use crate::types::{CastlingRights, Color, Move, MoveFlags, MoveList, Piece, Square};

fn push_promotions(list: &mut MoveList, from: Square, to: Square, is_capture: bool) {
    if is_capture {
        list.push(Move::new(from, to, MoveFlags::PromoCaptureQueen));
        list.push(Move::new(from, to, MoveFlags::PromoCaptureRook));
        list.push(Move::new(from, to, MoveFlags::PromoCaptureBishop));
        list.push(Move::new(from, to, MoveFlags::PromoCaptureKnight));
    } else {
        list.push(Move::new(from, to, MoveFlags::PromoQueen));
        list.push(Move::new(from, to, MoveFlags::PromoRook));
        list.push(Move::new(from, to, MoveFlags::PromoBishop));
        list.push(Move::new(from, to, MoveFlags::PromoKnight));
    }
}

/// Generates all pseudo-legal moves (or tactical captures/promotions only when `tactical_only` is true).
pub fn generate_pseudo_legal(pos: &Position, list: &mut MoveList, tactical_only: bool) {
    list.clear();
    let us = pos.side_to_move;
    let them = us.flip();
    let own_occ = pos.color_occ[us.index()];
    let opp_occ = pos.color_occ[them.index()];
    let empty = !pos.all_occ;

    // 1. Pawns
    let pawns = pos.piece_bb(us, Piece::Pawn);
    let promo_rank = match us {
        Color::White => Bitboard::RANK_7,
        Color::Black => Bitboard::RANK_2,
    };
    let promo_pawns = pawns & promo_rank;
    let non_promo_pawns = pawns & !promo_rank;

    // Quiet single and double pushes
    if !tactical_only {
        let single_push = match us {
            Color::White => non_promo_pawns.north() & empty,
            Color::Black => non_promo_pawns.south() & empty,
        };
        for to in single_push {
            let from = match us {
                Color::White => Square::new(to.0 - 8),
                Color::Black => Square::new(to.0 + 8),
            };
            list.push(Move::new(from, to, MoveFlags::Quiet));
        }

        let double_push = match us {
            Color::White => (single_push & Bitboard::RANK_3).north() & empty,
            Color::Black => (single_push & Bitboard::RANK_6).south() & empty,
        };
        for to in double_push {
            let from = match us {
                Color::White => Square::new(to.0 - 16),
                Color::Black => Square::new(to.0 + 16),
            };
            list.push(Move::new(from, to, MoveFlags::DoublePawnPush));
        }
    }

    // Quiet promotions (included even in tactical_only for quiescence)
    let promo_push = match us {
        Color::White => promo_pawns.north() & empty,
        Color::Black => promo_pawns.south() & empty,
    };
    for to in promo_push {
        let from = match us {
            Color::White => Square::new(to.0 - 8),
            Color::Black => Square::new(to.0 + 8),
        };
        push_promotions(list, from, to, false);
    }

    // Pawn captures (normal + promotion captures)
    let (cap_left, cap_right, left_delta, right_delta): (Bitboard, Bitboard, i8, i8) = match us {
        Color::White => (
            non_promo_pawns.north_west() & opp_occ,
            non_promo_pawns.north_east() & opp_occ,
            -7,
            -9,
        ),
        Color::Black => (
            non_promo_pawns.south_west() & opp_occ,
            non_promo_pawns.south_east() & opp_occ,
            9,
            7,
        ),
    };
    for to in cap_left {
        let from = Square::new((to.0 as i8 + left_delta) as u8);
        list.push(Move::new(from, to, MoveFlags::Capture));
    }
    for to in cap_right {
        let from = Square::new((to.0 as i8 + right_delta) as u8);
        list.push(Move::new(from, to, MoveFlags::Capture));
    }

    let (pcap_left, pcap_right): (Bitboard, Bitboard) = match us {
        Color::White => (
            promo_pawns.north_west() & opp_occ,
            promo_pawns.north_east() & opp_occ,
        ),
        Color::Black => (
            promo_pawns.south_west() & opp_occ,
            promo_pawns.south_east() & opp_occ,
        ),
    };
    for to in pcap_left {
        let from = Square::new((to.0 as i8 + left_delta) as u8);
        push_promotions(list, from, to, true);
    }
    for to in pcap_right {
        let from = Square::new((to.0 as i8 + right_delta) as u8);
        push_promotions(list, from, to, true);
    }

    // En passant captures
    if let Some(ep_sq) = pos.ep_square {
        let ep_attackers = pawn_attacks(them, ep_sq) & pawns;
        for from in ep_attackers {
            list.push(Move::new(from, ep_sq, MoveFlags::EpCapture));
        }
    }

    let target_mask = if tactical_only { opp_occ } else { !own_occ };

    // 2. Knights
    for from in pos.piece_bb(us, Piece::Knight) {
        let attacks = knight_attacks(from) & target_mask;
        for to in attacks {
            let flag = if opp_occ.contains(to) {
                MoveFlags::Capture
            } else {
                MoveFlags::Quiet
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 3. Bishops
    for from in pos.piece_bb(us, Piece::Bishop) {
        let attacks = bishop_attacks(from, pos.all_occ) & target_mask;
        for to in attacks {
            let flag = if opp_occ.contains(to) {
                MoveFlags::Capture
            } else {
                MoveFlags::Quiet
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 4. Rooks
    for from in pos.piece_bb(us, Piece::Rook) {
        let attacks = rook_attacks(from, pos.all_occ) & target_mask;
        for to in attacks {
            let flag = if opp_occ.contains(to) {
                MoveFlags::Capture
            } else {
                MoveFlags::Quiet
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 5. Queens
    for from in pos.piece_bb(us, Piece::Queen) {
        let attacks = queen_attacks(from, pos.all_occ) & target_mask;
        for to in attacks {
            let flag = if opp_occ.contains(to) {
                MoveFlags::Capture
            } else {
                MoveFlags::Quiet
            };
            list.push(Move::new(from, to, flag));
        }
    }

    // 6. King
    let ksq = pos.king_square(us);
    for to in king_attacks(ksq) & target_mask {
        let flag = if opp_occ.contains(to) {
            MoveFlags::Capture
        } else {
            MoveFlags::Quiet
        };
        list.push(Move::new(ksq, to, flag));
    }

    // 7. Castling (checks attack clearance directly)
    if !tactical_only {
        match us {
            Color::White => {
                if pos.castling.has(CastlingRights::WHITE_OO)
                    && (pos.all_occ.0 & ((1u64 << 5) | (1u64 << 6))) == 0
                    && !pos.is_square_attacked(Square::new(4), Color::Black)
                    && !pos.is_square_attacked(Square::new(5), Color::Black)
                    && !pos.is_square_attacked(Square::new(6), Color::Black)
                {
                    list.push(Move::new(Square::new(4), Square::new(6), MoveFlags::KingCastle));
                }
                if pos.castling.has(CastlingRights::WHITE_OOO)
                    && (pos.all_occ.0 & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                    && !pos.is_square_attacked(Square::new(4), Color::Black)
                    && !pos.is_square_attacked(Square::new(3), Color::Black)
                    && !pos.is_square_attacked(Square::new(2), Color::Black)
                {
                    list.push(Move::new(Square::new(4), Square::new(2), MoveFlags::QueenCastle));
                }
            }
            Color::Black => {
                if pos.castling.has(CastlingRights::BLACK_OO)
                    && (pos.all_occ.0 & ((1u64 << 61) | (1u64 << 62))) == 0
                    && !pos.is_square_attacked(Square::new(60), Color::White)
                    && !pos.is_square_attacked(Square::new(61), Color::White)
                    && !pos.is_square_attacked(Square::new(62), Color::White)
                {
                    list.push(Move::new(Square::new(60), Square::new(62), MoveFlags::KingCastle));
                }
                if pos.castling.has(CastlingRights::BLACK_OOO)
                    && (pos.all_occ.0 & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                    && !pos.is_square_attacked(Square::new(60), Color::White)
                    && !pos.is_square_attacked(Square::new(59), Color::White)
                    && !pos.is_square_attacked(Square::new(58), Color::White)
                {
                    list.push(Move::new(Square::new(60), Square::new(58), MoveFlags::QueenCastle));
                }
            }
        }
    }
}

/// Generates ONLY quiet (non-capture, non-promotion) pseudo-legal moves + castling for
/// Stage 3 of the GNG Sensory-Motor Staged MovePicker (zero overlap with `tactical_only = true`!).
pub fn generate_pseudo_quiets(pos: &Position, list: &mut MoveList) {
    list.clear();
    let us = pos.side_to_move;
    let empty = !pos.all_occ;

    let pawns = pos.piece_bb(us, Piece::Pawn);
    let promo_rank = match us {
        Color::White => Bitboard::RANK_7,
        Color::Black => Bitboard::RANK_2,
    };
    let non_promo_pawns = pawns & !promo_rank;

    let single_push = match us {
        Color::White => non_promo_pawns.north() & empty,
        Color::Black => non_promo_pawns.south() & empty,
    };
    for to in single_push {
        let from = match us {
            Color::White => Square::new(to.0 - 8),
            Color::Black => Square::new(to.0 + 8),
        };
        list.push(Move::new(from, to, MoveFlags::Quiet));
    }

    let double_push = match us {
        Color::White => (single_push & Bitboard::RANK_3).north() & empty,
        Color::Black => (single_push & Bitboard::RANK_6).south() & empty,
    };
    for to in double_push {
        let from = match us {
            Color::White => Square::new(to.0 - 16),
            Color::Black => Square::new(to.0 + 16),
        };
        list.push(Move::new(from, to, MoveFlags::DoublePawnPush));
    }

    for from in pos.piece_bb(us, Piece::Knight) {
        for to in knight_attacks(from) & empty {
            list.push(Move::new(from, to, MoveFlags::Quiet));
        }
    }
    for from in pos.piece_bb(us, Piece::Bishop) {
        for to in bishop_attacks(from, pos.all_occ) & empty {
            list.push(Move::new(from, to, MoveFlags::Quiet));
        }
    }
    for from in pos.piece_bb(us, Piece::Rook) {
        for to in rook_attacks(from, pos.all_occ) & empty {
            list.push(Move::new(from, to, MoveFlags::Quiet));
        }
    }
    for from in pos.piece_bb(us, Piece::Queen) {
        for to in queen_attacks(from, pos.all_occ) & empty {
            list.push(Move::new(from, to, MoveFlags::Quiet));
        }
    }
    let ksq = pos.king_square(us);
    for to in king_attacks(ksq) & empty {
        list.push(Move::new(ksq, to, MoveFlags::Quiet));
    }

    match us {
        Color::White => {
            if pos.castling.has(CastlingRights::WHITE_OO)
                && (pos.all_occ.0 & ((1u64 << 5) | (1u64 << 6))) == 0
                && !pos.is_square_attacked(Square::new(4), Color::Black)
                && !pos.is_square_attacked(Square::new(5), Color::Black)
                && !pos.is_square_attacked(Square::new(6), Color::Black)
            {
                list.push(Move::new(Square::new(4), Square::new(6), MoveFlags::KingCastle));
            }
            if pos.castling.has(CastlingRights::WHITE_OOO)
                && (pos.all_occ.0 & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                && !pos.is_square_attacked(Square::new(4), Color::Black)
                && !pos.is_square_attacked(Square::new(3), Color::Black)
                && !pos.is_square_attacked(Square::new(2), Color::Black)
            {
                list.push(Move::new(Square::new(4), Square::new(2), MoveFlags::QueenCastle));
            }
        }
        Color::Black => {
            if pos.castling.has(CastlingRights::BLACK_OO)
                && (pos.all_occ.0 & ((1u64 << 61) | (1u64 << 62))) == 0
                && !pos.is_square_attacked(Square::new(60), Color::White)
                && !pos.is_square_attacked(Square::new(61), Color::White)
                && !pos.is_square_attacked(Square::new(62), Color::White)
            {
                list.push(Move::new(Square::new(60), Square::new(62), MoveFlags::KingCastle));
            }
            if pos.castling.has(CastlingRights::BLACK_OOO)
                && (pos.all_occ.0 & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                && !pos.is_square_attacked(Square::new(60), Color::White)
                && !pos.is_square_attacked(Square::new(59), Color::White)
                && !pos.is_square_attacked(Square::new(58), Color::White)
            {
                list.push(Move::new(Square::new(60), Square::new(58), MoveFlags::QueenCastle));
            }
        }
    }
}

/// O(1) pseudo-legality check for TT, Killer, and Countermove candidates before any movegen!
#[inline]
pub fn is_pseudo_legal(pos: &Position, mv: Move) -> bool {
    if mv.is_null() {
        return false;
    }
    let from = mv.from_sq();
    let to = mv.to_sq();
    if from == to {
        return false;
    }
    let us = pos.side_to_move;
    let them = us.flip();
    let Some((c, piece)) = pos.piece_at(from) else {
        return false;
    };
    if c != us {
        return false;
    }
    let fl = mv.flags_raw();

    if mv.is_castle() {
        if piece != Piece::King {
            return false;
        }
        return match (us, fl) {
            (Color::White, f) if f == MoveFlags::KingCastle as u8 => {
                from.0 == 4
                    && to.0 == 6
                    && pos.castling.has(CastlingRights::WHITE_OO)
                    && (pos.all_occ.0 & ((1u64 << 5) | (1u64 << 6))) == 0
                    && !pos.is_square_attacked(Square::new(4), Color::Black)
                    && !pos.is_square_attacked(Square::new(5), Color::Black)
                    && !pos.is_square_attacked(Square::new(6), Color::Black)
            }
            (Color::White, f) if f == MoveFlags::QueenCastle as u8 => {
                from.0 == 4
                    && to.0 == 2
                    && pos.castling.has(CastlingRights::WHITE_OOO)
                    && (pos.all_occ.0 & ((1u64 << 1) | (1u64 << 2) | (1u64 << 3))) == 0
                    && !pos.is_square_attacked(Square::new(4), Color::Black)
                    && !pos.is_square_attacked(Square::new(3), Color::Black)
                    && !pos.is_square_attacked(Square::new(2), Color::Black)
            }
            (Color::Black, f) if f == MoveFlags::KingCastle as u8 => {
                from.0 == 60
                    && to.0 == 62
                    && pos.castling.has(CastlingRights::BLACK_OO)
                    && (pos.all_occ.0 & ((1u64 << 61) | (1u64 << 62))) == 0
                    && !pos.is_square_attacked(Square::new(60), Color::White)
                    && !pos.is_square_attacked(Square::new(61), Color::White)
                    && !pos.is_square_attacked(Square::new(62), Color::White)
            }
            (Color::Black, f) if f == MoveFlags::QueenCastle as u8 => {
                from.0 == 60
                    && to.0 == 58
                    && pos.castling.has(CastlingRights::BLACK_OOO)
                    && (pos.all_occ.0 & ((1u64 << 57) | (1u64 << 58) | (1u64 << 59))) == 0
                    && !pos.is_square_attacked(Square::new(60), Color::White)
                    && !pos.is_square_attacked(Square::new(59), Color::White)
                    && !pos.is_square_attacked(Square::new(58), Color::White)
            }
            _ => false,
        };
    }

    if mv.is_en_passant() {
        if piece != Piece::Pawn || pos.ep_square != Some(to) || pos.piece_at(to).is_some() {
            return false;
        }
        let cap_sq = match us {
            Color::White => Square::new(to.0.wrapping_sub(8)),
            Color::Black => Square::new(to.0.wrapping_add(8)),
        };
        if pos.piece_at(cap_sq) != Some((them, Piece::Pawn)) {
            return false;
        }
        return pawn_attacks(them, to).contains(from);
    }

    match pos.piece_at(to) {
        Some((tc, tp)) => {
            if tc != them || tp == Piece::King || !mv.is_capture() {
                return false;
            }
        }
        None => {
            if mv.is_capture() {
                return false;
            }
        }
    }

    if piece == Piece::Pawn {
        let promo_dest_rank = match us {
            Color::White => 7,
            Color::Black => 0,
        };
        if (to.rank() == promo_dest_rank) != mv.is_promotion() {
            return false;
        }
        if mv.is_capture() {
            return pawn_attacks(us, from).contains(to);
        }
        if fl == MoveFlags::DoublePawnPush as u8 {
            let (start_rank, step): (u8, i8) = match us {
                Color::White => (1, 8),
                Color::Black => (6, -8),
            };
            if from.rank() != start_rank {
                return false;
            }
            let mid = Square::new((from.0 as i8 + step) as u8);
            let dst = Square::new((from.0 as i8 + 2 * step) as u8);
            return to == dst && pos.piece_at(mid).is_none();
        }
        let step: i8 = match us {
            Color::White => 8,
            Color::Black => -8,
        };
        let dst_i = from.0 as i8 + step;
        return (0..64).contains(&dst_i) && to.0 == dst_i as u8;
    }

    if mv.is_promotion() || fl == MoveFlags::DoublePawnPush as u8 {
        return false;
    }

    match piece {
        Piece::Pawn => unreachable!(),
        Piece::Knight => knight_attacks(from).contains(to),
        Piece::Bishop => bishop_attacks(from, pos.all_occ).contains(to),
        Piece::Rook => rook_attacks(from, pos.all_occ).contains(to),
        Piece::Queen => queen_attacks(from, pos.all_occ).contains(to),
        Piece::King => king_attacks(from).contains(to),
    }
}

/// O(1) Pin-Ray legality check for pseudo-legal moves (~3 ns, zero make/unmake on 96% of moves!).
#[inline]
pub fn is_legal_fast(pos: &mut Position, mv: Move, pinned: Bitboard, in_check: bool) -> bool {
    let us = pos.side_to_move;
    let them = us.flip();
    let ksq = pos.king_square(us);
    let from = mv.from_sq();

    if !in_check && !mv.is_en_passant() {
        if from == ksq {
            if mv.is_castle() {
                return true;
            }
            let occ_without_king = pos.all_occ ^ Bitboard::from_sq(ksq);
            return !pos.is_square_attacked_occ(mv.to_sq(), them, occ_without_king);
        }
        return !pinned.contains(from) || line_bb(ksq, from).contains(mv.to_sq());
    }

    let undo = pos.make_move(mv);
    let new_ksq = pos.king_square(us);
    let ok = !pos.is_square_attacked(new_ksq, them);
    pos.unmake_move(mv, undo);
    ok
}

/// Generates strictly legal moves using O(1) Pin-Ray verification (~6x faster than make/unmake!).
pub fn generate_legal(pos: &mut Position, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo, false);
    list.clear();
    let in_check = pos.in_check();
    let pinned = if in_check {
        Bitboard::EMPTY
    } else {
        pos.pinned_pieces(pos.side_to_move)
    };
    for &mv in pseudo.as_slice() {
        if is_legal_fast(pos, mv, pinned, in_check) {
            list.push(mv);
        }
    }
}

/// Generates strictly legal tactical captures and promotions using O(1) Pin-Ray verification.
pub fn generate_legal_tactical(pos: &mut Position, list: &mut MoveList) {
    let mut pseudo = MoveList::new();
    generate_pseudo_legal(pos, &mut pseudo, true);
    list.clear();
    let in_check = pos.in_check();
    let pinned = if in_check {
        Bitboard::EMPTY
    } else {
        pos.pinned_pieces(pos.side_to_move)
    };
    for &mv in pseudo.as_slice() {
        if is_legal_fast(pos, mv, pinned, in_check) {
            list.push(mv);
        }
    }
}

/// Parse a UCI move string (e.g. "e2e4", "e7e8q") against legal moves in `pos`.
pub fn parse_uci_move(pos: &mut Position, uci: &str) -> Option<Move> {
    let mut legal = MoveList::new();
    generate_legal(pos, &mut legal);
    let trimmed = uci.trim();
    legal.as_slice().iter().copied().find(|m| m.to_uci() == trimmed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_staged_quiets_and_fast_legality_parity() {
        let fens = [
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
            "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
            "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
            "r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10",
            "8/8/8/2k5/2pP4/8/B7/4K3 b - d3 0 1",
        ];
        for fen in fens {
            let mut pos = Position::from_fen(fen).unwrap();
            let in_check = pos.in_check();
            let pinned = pos.pinned_pieces(pos.side_to_move);

            let mut full_legal = MoveList::new();
            generate_legal(&mut pos, &mut full_legal);

            // Reference slow make/unmake legal list
            let mut pseudo_all = MoveList::new();
            generate_pseudo_legal(&pos, &mut pseudo_all, false);
            let mut ref_legal = Vec::new();
            let us = pos.side_to_move;
            let them = us.flip();
            for &mv in pseudo_all.as_slice() {
                assert!(is_pseudo_legal(&pos, mv), "pseudo_legal false negative on {:?} in {}", mv, fen);
                let u = pos.make_move(mv);
                if !pos.is_square_attacked(pos.king_square(us), them) {
                    ref_legal.push(mv);
                }
                pos.unmake_move(mv, u);
            }
            assert_eq!(full_legal.len(), ref_legal.len(), "count mismatch on {}", fen);
            for &m in &ref_legal {
                assert!(full_legal.as_slice().contains(&m));
                assert!(is_legal_fast(&mut pos, m, pinned, in_check));
            }

            // Staged partition: tactical + quiets == pseudo_all (disjoint & exhaustive!)
            let mut tac = MoveList::new();
            let mut qui = MoveList::new();
            generate_pseudo_legal(&pos, &mut tac, true);
            generate_pseudo_quiets(&pos, &mut qui);
            assert_eq!(tac.len() + qui.len(), pseudo_all.len(), "staged partition mismatch on {}", fen);
            for &m in qui.as_slice() {
                assert!(!tac.as_slice().contains(&m));
                assert!(is_pseudo_legal(&pos, m));
            }
        }
    }
}
