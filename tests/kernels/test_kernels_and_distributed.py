"""Pyramid Layer 2: Kernel equivalence, MoLE routing math, 1-vs-N FSDP2 parity, & DCP recovery."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evograph.graph.commands import CommandManager
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.uow import InMemoryUnitOfWork
from evograph.guardrails.cypher_ast import CypherASTValidator
from evograph.ingestion.seed_corpus import seed_golden_corpus
from evograph.kernels.swiglu_triton import (
    apply_liger_optimizations,
    swiglu_reference_python,
    swiglu_tiled_python,
)
from evograph.training.fsdp2_trainer import (
    DCPCheckpointManager,
    FullShardBF16Strategy,
    HybridZero2BF16Strategy,
    QLoRAFSDP2Strategy,
    simulate_data_parallel_training_run,
)
from evograph.training.mole import (
    MOLE_EXPERT_NAMES,
    MoLEConfig,
    compute_topk_routing_and_aux_loss_python,
)
from evograph.training.synthetic_data import (
    export_trajectories_jsonl,
    generate_synthetic_trajectories,
)
from evograph.training.tracks_2_3_eval import (
    build_track2_experiment_matrix,
    evaluate_track3_moe_routing_comparison,
)


@pytest.mark.kernel
@given(
    n=st.integers(min_value=1, max_value=300),
    block_size=st.sampled_from([16, 32, 64, 128]),
)
@settings(max_examples=40, deadline=None)
def test_tiled_swiglu_exact_numerical_equivalence_with_reference(
    n: int,
    block_size: int,
) -> None:
    """Block-tiled SwiGLU (including non-multiple tail masks) must match exact FP64 reference."""
    gate = [math.sin(i * 0.37) * 5.0 for i in range(n)]
    up = [math.cos(i * 0.21) * 3.0 for i in range(n)]

    ref = swiglu_reference_python(gate, up)
    tiled = swiglu_tiled_python(gate, up, block_size=block_size)

    for a, b in zip(ref, tiled, strict=True):
        assert math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12)


@pytest.mark.kernel
def test_liger_patch_graceful_report_and_torch_assert_close_when_installed() -> None:
    status = apply_liger_optimizations(model_family="qwen3")
    assert status["model_family"] == "qwen3"
    assert status["fused_linear_cross_entropy"] is True

    try:
        import torch
        import torch.nn.functional as F  # noqa: N812

        from evograph.kernels.swiglu_triton import fused_swiglu_triton

        g = torch.randn((32, 128), dtype=torch.float32)
        u = torch.randn((32, 128), dtype=torch.float32)
        expected = F.silu(g) * u
        actual = fused_swiglu_triton(g, u)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
    except ImportError:
        pass


@pytest.mark.kernel
def test_mole_topk_routing_and_switch_load_balancing_loss_invariants() -> None:
    assert MOLE_EXPERT_NAMES == ("mech_interp", "graph_ml", "causal_ai", "bridge_cypher")
    cfg = MoLEConfig()
    assert cfg.num_experts == 4
    assert cfg.top_k == 2

    # 1. Perfectly uniform logits -> minimum theoretical Switch aux loss = 1.0, entropy = 1.0
    uniform_logits = [[0.0, 0.0, 0.0, 0.0] for _ in range(8)]
    routes, u_stats = compute_topk_routing_and_aux_loss_python(uniform_logits, top_k=2)
    assert all(len(r) == 2 for r in routes)
    assert all(math.isclose(sum(w for _, w in r), 1.0, abs_tol=1e-9) for r in routes)
    assert u_stats.aux_load_balance_loss == pytest.approx(1.0, abs=1e-5)

    # 2. Collapsed routing (all tokens pick expert 0) -> strictly higher aux loss (> 1.0)
    collapsed_logits = [[10.0, -5.0, -5.0, -5.0] for _ in range(8)]
    _, c_stats = compute_topk_routing_and_aux_loss_python(collapsed_logits, top_k=1)
    assert c_stats.aux_load_balance_loss > 3.5
    assert c_stats.normalized_entropy == pytest.approx(0.0, abs=1e-5)


@pytest.mark.kernel
def test_fsdp2_1_vs_n_worker_loss_parity_and_mid_epoch_worker_kill_dcp_recovery(
    tmp_path: Path,
) -> None:
    """Verify exact 1-vs-N worker parity and lossless mid-epoch worker-kill DCP recovery."""
    # Deterministic synthetic regression dataset (24 samples -> 6 steps at global_batch=4)
    dataset = [
        ([math.sin(i * 0.5), math.cos(i * 0.3), (i % 5) * 0.25], math.sin(i * 0.5) * 2.0 - 0.5)
        for i in range(24)
    ]
    init_w = [0.1, -0.2, 0.3]

    # 1. 1-worker vs 2-worker vs 4-worker exact loss & weight parity
    w1, losses1 = simulate_data_parallel_training_run(
        dataset, initial_weights=init_w, world_size=1, lr=0.05
    )
    w2, losses2 = simulate_data_parallel_training_run(
        dataset, initial_weights=init_w, world_size=2, lr=0.05
    )
    w4, losses4 = simulate_data_parallel_training_run(
        dataset, initial_weights=init_w, world_size=4, lr=0.05
    )

    for a, b, c in zip(w1, w2, w4, strict=True):
        assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(a, c, rel_tol=1e-11, abs_tol=1e-11)
    for l1, l2, l4 in zip(losses1, losses2, losses4, strict=True):
        assert math.isclose(l1, l2, rel_tol=1e-11, abs_tol=1e-11)
        assert math.isclose(l1, l4, rel_tol=1e-11, abs_tol=1e-11)

    # 2. Mid-epoch worker-kill at step 3, followed by DCP checkpoint resume to step 6
    ckpt_mgr = DCPCheckpointManager(tmp_path / "dcp_checkpoints")
    with pytest.raises(RuntimeError, match="Simulated mid-epoch worker kill at step 3"):
        simulate_data_parallel_training_run(
            dataset,
            initial_weights=init_w,
            world_size=4,
            lr=0.05,
            checkpoint_manager=ckpt_mgr,
            kill_after_step=3,
        )

    restored = ckpt_mgr.load_latest_portable()
    assert restored is not None
    assert restored.step == 3

    # Resume on a different worker count (world_size=2) -> must match uninterrupted final weights!
    w_resumed, losses_tail = simulate_data_parallel_training_run(
        dataset,
        initial_weights=[999.0, 999.0, 999.0],  # ignored because DCP checkpoint overrides
        world_size=2,
        lr=0.05,
        checkpoint_manager=ckpt_mgr,
    )
    assert len(losses_tail) == 3
    for a, b in zip(w1, w_resumed, strict=True):
        assert math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-11)

    # Verify all 3 Strategy FSDP2 sharding configs
    assert FullShardBF16Strategy().config.reshard_after_forward is True
    assert HybridZero2BF16Strategy().config.reshard_after_forward is False
    assert QLoRAFSDP2Strategy().config.param_dtype == "nf4_qlora"


@pytest.mark.kernel
def test_synthetic_multihop_trajectories_and_tracks_2_3_matrices(tmp_path: Path) -> None:
    store = InMemoryGraphStore()

    def uow_factory() -> InMemoryUnitOfWork:
        return InMemoryUnitOfWork(store)

    seed_golden_corpus(uow_factory=uow_factory, command_manager=CommandManager(uow_factory))

    with uow_factory() as uow:
        trajectories = generate_synthetic_trajectories(
            uow.repo, max_hops=3, max_trajectories=40, use_ray_data=False
        )

    assert len(trajectories) >= 20
    # Every generated NL2Cypher target must pass the read-only Cypher AST validator!
    validator = CypherASTValidator()
    for traj in trajectories:
        assert validator.validate(traj.target_cypher).is_valid is True

    # Ensure multiple domain experts including cross-domain bridge_cypher are represented
    tags = {t.expert_tag for t in trajectories}
    assert "bridge_cypher" in tags
    assert len(tags) >= 3

    out_file = tmp_path / "trajectories.jsonl"
    written = export_trajectories_jsonl(trajectories, out_file)
    assert written == len(trajectories)
    assert out_file.exists()

    track2 = build_track2_experiment_matrix()
    assert len(track2) == 12
    track3 = evaluate_track3_moe_routing_comparison()
    assert len(track3) == 3
    assert track3[1].cross_domain_synthesis_score > track3[0].cross_domain_synthesis_score
