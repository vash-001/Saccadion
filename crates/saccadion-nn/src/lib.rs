//! Saccadion-1 Pure-Rust Neural Architecture (All 9 FlyWire v783 Circuits).

pub mod calyx;
pub mod config;
pub mod plasticity;
pub mod simd;
pub mod stream_a;
pub mod stream_b;
pub mod weights;

pub use calyx::{
    calyx_eval, calyx_policy_prepare, calyx_policy_score, CalyxConfig, CalyxEval, CalyxNet, CalyxStack, CalyxWork,
};
pub use config::ModelConfig;
pub use plasticity::{DopaminePlasticityState, PlasticityParams, SparseActiveKc};
pub use stream_a::{
    evaluate_giant_fiber_cp, evaluate_stream_a, fast_lateral_horn_alert, GiantFiberStack,
    LateralHornVeto, StreamAOutput, StreamAWorkspace,
};
pub use stream_b::{evaluate_stream_b, evaluate_stream_b_cancellable, PolicyMoveScore, StreamBOutput};
pub use weights::SaccadionWeights;

#[cfg(test)]
mod tests {
    use super::*;
    use saccadion_chess::movegen::generate_legal;
    use saccadion_chess::position::Position;
    use saccadion_chess::types::MoveList;

    #[test]
    fn test_avx2_scalar_parity() {
        let a: Vec<f32> = (0..131).map(|i| (i as f32 * 0.13).sin()).collect();
        let b: Vec<f32> = (0..131).map(|i| (i as f32 * 0.27).cos()).collect();
        let d_simd = simd::dot_f32(&a, &b);
        let d_scal = simd::dot_f32_scalar(&a, &b);
        assert!((d_simd - d_scal).abs() < 1e-4, "simd={} scalar={}", d_simd, d_scal);

        let mut dst_simd = a.clone();
        let mut dst_scal = a.clone();
        simd::axpy_f32(&mut dst_simd, &b, 0.37);
        simd::axpy_f32_scalar(&mut dst_scal, &b, 0.37);
        for i in 0..a.len() {
            assert!((dst_simd[i] - dst_scal[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn test_full_dual_stream_and_dopamine_plasticity() {
        let cfg = ModelConfig::tiny();
        let weights = SaccadionWeights::init_random(cfg.clone(), 42);
        let mut ws = StreamAWorkspace::new(&weights);
        let mut plasticity = DopaminePlasticityState::new(&cfg);

        let mut pos = Position::startpos();
        let mut legal = MoveList::new();
        generate_legal(&mut pos, &mut legal);

        // Initial evaluation with zero fast weights
        let out_a0 = evaluate_stream_a(&pos, &weights, &mut ws, Some(&plasticity), None, 1.0);
        assert!(out_a0.total_cp.is_finite());
        assert_eq!(out_a0.gamma_cp, 0.0);
        assert_eq!(out_a0.game_cp, 0.0);

        // Run Stream B Deep Strategic Brain
        let novelty = plasticity.mbon_alpha_prime3_novelty(&out_a0.active_apbp_stm, true);
        let out_b = evaluate_stream_b(
            &pos,
            &legal,
            &weights,
            &out_a0.mbon_summary,
            out_a0.sez_cp,
            Some(&plasticity),
            novelty,
            1.0,
            true,
        );
        assert!(out_b.deep_cp.is_finite());
        assert_eq!(out_b.policy_moves.len(), 20);
        let prob_sum: f32 = out_b.policy_moves.iter().map(|m| m.prob).sum();
        assert!((prob_sum - 1.0).abs() < 1e-4);
        assert_eq!(out_b.creative_plans.len(), 4);
        assert!(out_b.ticks_used >= 2 && out_b.ticks_used <= cfg.cx_max_ticks);

        // Inject Stream B top-down seed and simulate a sharp PPL1 blunder alarm
        plasticity.inject_stream_b_seed(&out_b.gamma_seed, &out_b.gamma_seed, 0.25);
        let mut active_probe = out_a0.active_gamma_stm.clone();
        if active_probe.items.is_empty() {
            active_probe.push(0, 0.5);
        }
        plasticity.accumulate_eligibility(&active_probe, &out_a0.active_gamma_opp);
        plasticity.apply_dopamine_surprise(-300.0, &active_probe, &out_a0.active_gamma_opp);
        assert_eq!(plasticity.ppl1_updates, 1);

        // Trigger Dop1R2 causal reversal erosion (opposite-sign surprise) & MBON->DAN SOC feedback
        plasticity.apply_dopamine_surprise(250.0, &active_probe, &out_a0.active_gamma_opp);
        assert_eq!(plasticity.pam_updates, 1);
        assert_eq!(plasticity.dop1r2_erosions, 1);
        plasticity.apply_mbon_soc_feedback(120.0);
        assert_eq!(plasticity.soc_updates, 1);

        // Verify 3-Lobe Closed Cognitive Loop (gamma + DPM alpha'/beta' -> 32-dim MBON vector)
        plasticity.dpm_consolidate_move(180.0, &out_a0.active_apbp_stm, &out_a0.active_apbp_opp);
        let out_a1 = evaluate_stream_a(
            &pos,
            &weights,
            &mut ws,
            Some(&plasticity),
            Some(&out_b.centrifugal_kc_mask),
            1.0,
        );
        assert!(out_a1.gamma_cp.abs() <= plasticity.params.clamp_gamma_cp + 1e-4);
        assert!(out_a1.total_cp.is_finite());

        // Verify ucinewgame clean reset restores exact bit-identical baseline!
        plasticity.reset_game();
        assert!(plasticity.dw_gamma_mat_stm.iter().all(|&x| x == 0.0));
        assert!(plasticity.dw_apbp_mat_stm.iter().all(|&x| x == 0.0));
        let out_a_reset = evaluate_stream_a(&pos, &weights, &mut ws, Some(&plasticity), None, 1.0);
        assert!((out_a_reset.total_cp - out_a0.total_cp).abs() < 1e-5);

        // Verify Drosophila SEZ innate survival valence knows a Queen is worth ~900 cp from Epoch 0!
        let pos_q_down = Position::from_fen("rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1").unwrap();
        let out_qd = evaluate_stream_a(&pos_q_down, &weights, &mut ws, None, None, 1.0);
        let gf_qd = evaluate_giant_fiber_cp(&pos_q_down, &weights, &mut ws);
        assert!(out_qd.sez_cp < -850.0, "SEZ should value missing Queen ~-900 cp, got {}", out_qd.sez_cp);
        assert!(out_qd.slow_cp < -700.0, "Stream A should never evaluate missing Queen near 0, got {}", out_qd.slow_cp);
        assert!(gf_qd < -600, "Giant Fiber fast reflex must alarm on missing Queen, got {}", gf_qd);
    }

    #[test]
    fn test_saccnet_binary_roundtrip() {
        let cfg = ModelConfig::tiny();
        let weights = SaccadionWeights::init_random(cfg, 1337);
        let tmp_path = std::env::temp_dir().join("saccadion_tiny_test.saccnet");
        weights.save_saccnet(&tmp_path).expect("save .saccnet");
        let loaded = SaccadionWeights::load_saccnet(&tmp_path).expect("load .saccnet");
        let _ = std::fs::remove_file(&tmp_path);

        assert_eq!(weights.cfg, loaded.cfg);
        assert_eq!(weights.a_ft_weight.len(), loaded.a_ft_weight.len());
        assert_eq!(weights.a_ft_weight[123], loaded.a_ft_weight[123]);
        assert_eq!(weights.b_vdelta[7], loaded.b_vdelta[7]);
        assert_eq!(weights.b_pfl2_b, loaded.b_pfl2_b);

        let pos = Position::startpos();
        let mut ws1 = StreamAWorkspace::new(&weights);
        let mut ws2 = StreamAWorkspace::new(&loaded);
        let o1 = evaluate_stream_a(&pos, &weights, &mut ws1, None, None, 1.0);
        let o2 = evaluate_stream_a(&pos, &loaded, &mut ws2, None, None, 1.0);
        assert!((o1.total_cp - o2.total_cp).abs() < 1e-6);
    }

    #[test]
    fn test_finny_cache_matches_fresh_accumulator() {
        let cfg = ModelConfig::tiny();
        let weights = SaccadionWeights::init_random(cfg, 99);
        let mut ws_cached = StreamAWorkspace::new(&weights);
        let mut ws_fresh = StreamAWorkspace::new(&weights);

        let mut pos = Position::startpos();
        let _ = evaluate_stream_a(&pos, &weights, &mut ws_cached, None, None, 1.0);

        // Play a sequence including king move (e2e4 e7e5 e1e2)
        for uci in ["e2e4", "e7e5", "e1e2", "g8f6", "g1f3"] {
            let mv = saccadion_chess::movegen::parse_uci_move(&mut pos, uci).unwrap();
            pos.make_move(mv);
            let o_cached = evaluate_stream_a(&pos, &weights, &mut ws_cached, None, None, 1.0);
            ws_fresh.finny.clear();
            let o_fresh = evaluate_stream_a(&pos, &weights, &mut ws_fresh, None, None, 1.0);
            assert!(
                (o_cached.slow_cp - o_fresh.slow_cp).abs() < 1e-4,
                "Finny cache mismatch on {}: {} vs {}",
                uci,
                o_cached.slow_cp,
                o_fresh.slow_cp
            );
        }
    }

    #[test]
    fn test_giant_fiber_push_pop_stack_bit_exact() {
        let cfg = ModelConfig::tiny();
        let weights = SaccadionWeights::init_random(cfg, 2026);
        let mut ws_stack = StreamAWorkspace::new(&weights);
        let mut ws_fresh = StreamAWorkspace::new(&weights);

        // Position featuring castling, en-passant, promotion, captures, and king bucket crossings!
        let mut pos =
            Position::from_fen("r3k2r/pPppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1")
                .unwrap();
        ws_stack.gf_stack.reset_root(&pos, &weights, &mut ws_stack.finny_i16);
        assert_eq!(
            ws_stack.gf_stack.evaluate_ply(0, &pos, &weights),
            evaluate_giant_fiber_cp(&pos, &weights, &mut ws_fresh)
        );

        let moves = ["e1g1", "e8g8", "b7a8q", "c7c5", "d5c6", "b4c3", "f3f6", "g8h8"];
        let mut undos = Vec::new();
        for (ply, uci) in moves.iter().enumerate() {
            let mv = saccadion_chess::movegen::parse_uci_move(&mut pos, uci)
                .unwrap_or_else(|| panic!("illegal test move {} at ply {}", uci, ply));
            let undo = pos.make_move(mv);
            ws_stack.gf_stack.push_move(
                ply,
                mv,
                undo.captured,
                &pos,
                &weights,
                &mut ws_stack.finny_i16,
            );
            undos.push((mv, undo));
            ws_fresh.finny_i16.clear();
            let inc_cp = ws_stack.gf_stack.evaluate_ply(ply + 1, &pos, &weights);
            let ref_cp = evaluate_giant_fiber_cp(&pos, &weights, &mut ws_fresh);
            assert_eq!(
                inc_cp, ref_cp,
                "GiantFiberStack mismatch after {} at ply {}: inc={} vs fresh={}",
                uci,
                ply + 1,
                inc_cp,
                ref_cp
            );
        }

        // Verify O(1) pop restores exact parent evaluations back to ply 0!
        for ply in (0..moves.len()).rev() {
            let (mv, undo) = undos.pop().unwrap();
            pos.unmake_move(mv, undo);
            ws_fresh.finny_i16.clear();
            assert_eq!(
                ws_stack.gf_stack.evaluate_ply(ply, &pos, &weights),
                evaluate_giant_fiber_cp(&pos, &weights, &mut ws_fresh)
            );
        }
    }
}
