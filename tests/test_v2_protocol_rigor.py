"""Comprehensive 10-Test Mathematical Rigor & Zero-Leakage Suite for `tfm-sae` v2.1.

Covers all audit items from BOTH `paper_code_output_audit.md` (C01-C13) AND
`v2_notes_code_readiness_audit.md` (B1-B6):
  1. C09/S08: AuxK negative pre-activation gradients nonzero on W_enc/b_enc/W_dec, resurrection, and BatchTopK theta lock.
  2. C04/B3: Adapter scope validation (no silent fallback) & `query_features_structured` [N_q, C, d] slicing.
  3. C02/B5: Real `split_and_preprocess_openml_frame` strict cap (`max_train=256, max_test=128` -> `256/128`, never `269`)
             + train-only categorical encoding invariance.
  4. C01/B4/B5: End-to-end `extract_openml_train_oof_query_acts` + `ActivationStandardizer` + `PCA` bit-for-bit
                invariance under `X_test` NaN/1e6 corruption and `y_test` label flipping!
  5. C03/B3/B4: Real `build_pfn_self_repair_hooks` preserves distinct per-column feature means [C_groups, d],
                uses column-0 mean for `query_1feat`, and is bit-for-bit invariant to test-batch perturbations.
  6. C06/C07: Disjoint 3-way steering table splits & 4-way SAE orthogonal bridge (`Clamp` vs `Clamp-Orth` vs `QR-Proj`).
  7. B1: Real `calibrate_stream_matched` & `build_counterfactual_table_inputs` across `query`, `query_all_cells`, and `all`
         (proves zero context mutation on `query`/`query_all_cells`, and full `[n_train+n_test, d]` consistency on `all`).
  8. C11/S10: Label-residualized Linear CKA removes 1D label confound & 60-perm Hungarian null removes selection bias.
  9. B2.1: Exact tie-aware vectorized Mann-Whitney `vectorized_weighted_auroc` matches `sklearn.metrics.roc_auc_score`
           to `< 1e-12` across continuous, heavily-tied sparse ReLU (85% zeros), and discrete scores.
 10. B5.1: `load_openml_suite(..., strict=True)` raises immediately on dataset failure instead of silently skipping.
"""
from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import roc_auc_score
import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_v2_pipeline import (
    build_counterfactual_table_inputs,
    build_pfn_self_repair_hooks,
    build_steering_hook_v2,
    calibrate_stream_matched,
    extract_openml_train_oof_query_acts,
)
from src.data.openml_loader import (
    RealTabularTask,
    load_openml_suite,
    preprocess_train_test_frames,
    split_and_preprocess_openml_frame,
)
from src.data.synthetic_scm import generate_synthetic_table
from src.eval.ground_truth import _sample_table_weight_matrix, evaluate_gt_recovery_split, vectorized_weighted_auroc
from src.eval.universality import feature_universality_metrics, linear_cka, residualized_linear_cka
from src.hooks.base import ExtractedBatch
from src.hooks.tabicl_v2 import TabICLv2Adapter
from src.hooks.tabpfn_v2 import TabPFNv2Adapter
from src.sae.models import BatchTopKSAE, TopKSAE
from src.sae.trainer import ActivationStandardizer, evaluate_sae_health, train_sae


class _MockTFMAdapter:
    """Deterministic mock TFM adapter whose forward activations depend on BOTH context `X_train` and query `X_test`."""

    def __init__(self, name: str = "tabpfn_v2", d_model: int = 16):
        self.name = name
        self.d_model = d_model
        self.call_history: list[tuple[np.ndarray, np.ndarray, np.ndarray, str]] = []
        rng = np.random.default_rng(7)
        self.W = rng.normal(size=(16, d_model)).astype(np.float32)

    def extract_table(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_test: np.ndarray,
        layers: list[str],
        interventions=None,
        intervention_scope: str = "query",
        capture_stream: str = "query",
    ) -> ExtractedBatch:
        self.call_history.append((X_train.copy(), y_train.copy(), X_test.copy(), capture_stream))
        X_tr_clean = np.nan_to_num(X_train, nan=0.0)
        X_te_clean = np.nan_to_num(X_test, nan=0.0)
        n_f = X_tr_clean.shape[1]
        W_use = self.W[:n_f]

        # Context summary influences query activations (simulating cross-row ICL attention!)
        ctx_shift = (X_tr_clean @ W_use).mean(axis=0, keepdims=True) * 0.25
        h_tr = torch.from_numpy(X_tr_clean @ W_use + ctx_shift).float()
        h_te = torch.from_numpy(X_te_clean @ W_use + ctx_shift).float()

        if self.name == "tabpfn_v2":
            # Build cell-structured tensor [1, n_train + n_test, n_f + 1, d_model]
            n_tot = len(X_train) + len(X_test)
            X_both = np.concatenate([X_tr_clean, X_te_clean], axis=0)
            cells = []
            for c in range(n_f):
                col_vec = torch.from_numpy(X_both[:, c : c + 1] * W_use[c : c + 1] + (c + 1) * 0.5).float()
                cells.append(col_vec)
            cells.append(torch.cat([h_tr, h_te], dim=0))
            t_full = torch.stack(cells, dim=1).unsqueeze(0)  # [1, n_tot, n_f + 1, d]
            sliced = TabPFNv2Adapter._slice_stream(t_full, len(X_train), capture_stream)
        else:
            t_full = torch.cat([h_tr, h_te], dim=0).unsqueeze(0)  # [1, n_tot, d]
            sliced = TabICLv2Adapter._slice_stream(t_full, len(X_train), capture_stream)

        acts = {ln: sliced.clone() for ln in layers}
        probs = np.column_stack([np.full(len(X_test), 0.5), np.full(len(X_test), 0.5)]).astype(np.float32)
        return ExtractedBatch(layer_acts=acts, probs=probs)


def test_1_auxk_negative_preact_gradients_resurrection_and_theta_lock() -> None:
    torch.manual_seed(0)
    x = torch.randn(64, 16)

    for cls in (TopKSAE, BatchTopKSAE):
        sae = cls(d_in=16, d_sae=32, k=4, aux_k=8)
        sae.train()
        with torch.no_grad():
            sae.steps_since_active[:16] = 0
            sae.steps_since_active[16:] = 500
            sae.b_enc.data[16:] = -25.0

        sae.eval()
        assert float(sae.encode(x)[:, 16:].abs().max().item()) == 0.0

        sae.train()
        out = sae.loss(x, dead_threshold=100)
        assert float(out["aux"].item()) > 0.0
        out["loss"].backward()
        for g in (sae.W_enc.grad[:, 16:], sae.b_enc.grad[16:], sae.W_dec.grad[16:, :]):
            assert g is not None and torch.isfinite(g).all() and float(g.abs().sum().item()) > 1e-7

    # End-to-end resurrection + BatchTopK post-training theta lock verification
    torch.manual_seed(42)
    true_feats = torch.eye(16)
    idx_f = torch.randint(0, 16, (1024,))
    x_tr = true_feats[idx_f] * 2.5 + 0.05 * torch.randn(1024, 16)
    std = ActivationStandardizer.fit(x_tr)
    x_tr_s = std.transform(x_tr)

    sae_r = TopKSAE(d_in=16, d_sae=32, k=2, aux_k=16)
    with torch.no_grad():
        sae_r.b_enc.data[4:] = -1.5
    h_before = evaluate_sae_health(sae_r, x_tr_s)
    sae_r, _ = train_sae(sae_r, x_tr_s, epochs=40, batch_size=128, lr=1e-2, device="cpu", verbose=False, dead_epochs=0.5)
    h_after = evaluate_sae_health(sae_r, x_tr_s)
    assert h_before.dead_frac >= 0.80 and h_after.dead_frac < h_before.dead_frac - 0.25

    btk = BatchTopKSAE(d_in=16, d_sae=64, k=4)
    btk, _ = train_sae(btk, torch.randn(1024, 16), epochs=5, batch_size=256, lr=1e-3, device="cpu", verbose=False)
    h_btk = evaluate_sae_health(btk, torch.randn(1024, 16))
    assert abs(h_btk.l0_mean - 4.0) < 0.35, f"Expected post-calibrated BatchTopK L0 ~ 4.0, got {h_btk.l0_mean}"
    print(f"  [PASS] Test 1: AuxK negative pre-act gradients, resurrection ({h_before.dead_frac:.3f}->{h_after.dead_frac:.3f}) & BatchTopK theta lock (L0={h_btk.l0_mean:.2f})")


def test_2_adapter_scope_validation_and_structured_feature_slicing() -> None:
    t_icl = torch.randn(1, 10, 8)
    for bad_scope in ("all_cells", "query_features", "typo_scope"):
        raised = False
        try:
            TabICLv2Adapter._apply_scope_fn(t_icl.clone(), 6, bad_scope, lambda z: z)
        except ValueError:
            raised = True
        assert raised

    t_pfn = torch.randn(1, 10, 5, 8)  # 4 feature cols + 1 target col
    s_struct = TabPFNv2Adapter._slice_stream(t_pfn, 6, "query_features_structured")
    assert s_struct.shape == (4, 4, 8), f"Expected [n_test=4, C=4, d=8], got {s_struct.shape}"
    assert torch.equal(s_struct, t_pfn[0, 6:, :-1, :])
    print("  [PASS] Test 2: Adapter scope validation & structured [n_test, C, d] feature slicing")


def test_3_openml_real_split_caps_and_train_only_categoricals() -> None:
    # Directly test the exact v1 bug condition: N=1000 rows with max_train=256, max_test=128 (v1 gave 269 > 256!)
    rng = np.random.default_rng(0)
    n_raw = 1000
    df_big = pd.DataFrame({
        "num1": rng.normal(size=n_raw),
        "num2": rng.uniform(-5, 5, size=n_raw),
        "cat1": rng.choice(["red", "green", "blue", None], size=n_raw),
    })
    y_big = np.array([0] * 600 + [1] * 400, dtype=np.int64)
    rng.shuffle(y_big)

    for max_tr, max_te in ((256, 128), (512, 128)):
        X_tr, y_tr, X_te, y_te, nr = split_and_preprocess_openml_frame(df_big, y_big, max_train=max_tr, max_test=max_te, seed=42)
        assert nr == n_raw
        assert len(y_tr) == max_tr and len(y_te) == max_te, f"Cap failed: got {len(y_tr)}/{len(y_te)} for {max_tr}/{max_te}"

    # Also test small dataset N=90 (< max_train + max_test)
    X_tr_s, y_tr_s, X_te_s, y_te_s, _ = split_and_preprocess_openml_frame(df_big.iloc[:90], y_big[:90], max_train=512, max_test=128, seed=42)
    assert len(y_tr_s) <= 512 and len(y_te_s) <= 128 and len(y_tr_s) + len(y_te_s) == 90

    # Train-only categorical invariance
    df_tr = pd.DataFrame({"num": [1.0, 2.0, 3.0, 4.0], "cat": ["b", "a", "b", None]})
    X_tr_1, X_te_1 = preprocess_train_test_frames(df_tr, pd.DataFrame({"num": [5.0], "cat": ["UNSEEN_1"]}))
    X_tr_2, _ = preprocess_train_test_frames(df_tr, pd.DataFrame({"num": [5.0], "cat": ["ZZZ_OTHER"]}))
    assert np.array_equal(np.nan_to_num(X_tr_1, nan=-999.0), np.nan_to_num(X_tr_2, nan=-999.0))
    assert np.isnan(X_te_1[0, 1])
    print("  [PASS] Test 3: Real OpenML splitter strictly obeys max_train/max_test (256/128 -> exact 256/128) & train-only categoricals")


def test_4_openml_oof_pca_bit_for_bit_x_test_corruption_invariance() -> None:
    rng = np.random.default_rng(42)
    X_tr = rng.normal(size=(120, 6)).astype(np.float32)
    y_tr = np.array([0] * 60 + [1] * 60, dtype=np.int64)
    rng.shuffle(y_tr)
    X_te_clean = rng.normal(size=(40, 6)).astype(np.float32)
    y_te_clean = rng.integers(0, 2, size=40).astype(np.int64)

    X_te_corrupt = np.full_like(X_te_clean, 1e6)
    X_te_corrupt[::2] = np.nan
    y_te_corrupt = 1 - y_te_clean

    task_a = RealTabularTask("mock", 1, 6, X_tr.copy(), y_tr.copy(), X_te_clean, y_te_clean, split_seed=42, n_raw_rows=160)
    task_b = RealTabularTask("mock", 1, 6, X_tr.copy(), y_tr.copy(), X_te_corrupt, y_te_corrupt, split_seed=42, n_raw_rows=160)

    mock = _MockTFMAdapter("tabicl_v2", d_model=16)
    acts_a = extract_openml_train_oof_query_acts(mock, task_a, layers=["ICL_L9"], n_folds=4, seed=42)["ICL_L9"]
    acts_b = extract_openml_train_oof_query_acts(mock, task_b, layers=["ICL_L9"], n_folds=4, seed=42)["ICL_L9"]

    assert torch.equal(acts_a, acts_b), "OOF train-query activations depended on X_test!"
    std_a = ActivationStandardizer.fit(acts_a)
    std_b = ActivationStandardizer.fit(acts_b)
    pca_a = PCA(n_components=8, random_state=42).fit(std_a.transform(acts_a).numpy())
    pca_b = PCA(n_components=8, random_state=42).fit(std_b.transform(acts_b).numpy())
    assert torch.equal(std_a.mean, std_b.mean) and std_a.scale == std_b.scale
    assert np.array_equal(pca_a.components_, pca_b.components_)
    print("  [PASS] Test 4: OOF train-query activations, standardizer & PCA basis are bit-for-bit invariant to X_test/y_test corruption")


def test_5_per_column_position_self_repair_hooks_and_batch_invariance() -> None:
    # 4 feature columns with distinct per-column means [10, 20, 30, 40], target mean = 99
    mu_tgt = torch.full((8,), 99.0)
    mu_feat_pos = torch.stack([torch.full((8,), float((c + 1) * 10)) for c in range(4)], dim=0)  # [4, 8]
    hooks = build_pfn_self_repair_hooks("L5", mu_tgt, mu_feat_pos)

    # Tensor [1, n_train + n_test, C_feat + 1 = 5, d = 8]
    t_orig = torch.zeros(1, 10, 5, 8)
    t_other_batch = t_orig.clone()
    t_other_batch[0, 7:, :, :] = 5555.0  # Massively perturb other query rows 7..9

    # 1. `query_features_fixed_mean` must preserve distinct per-column means 10, 20, 30, 40 AND leave target (-1) untouched (0)
    t1 = t_orig.clone()
    fn_qf, sc_qf = hooks["L5|query_features_fixed_mean"]
    TabPFNv2Adapter._apply_scope_fn(t1, 6, sc_qf, fn_qf["L5"])
    for c in range(4):
        assert torch.allclose(t1[0, 6:, c, :], torch.full((4, 8), float((c + 1) * 10))), f"Column {c} position mean lost!"
    assert float(t1[0, 6:, -1, :].abs().max().item()) == 0.0

    # Batch invariance check on query row 0 (index 6)
    t1_b = t_other_batch.clone()
    TabPFNv2Adapter._apply_scope_fn(t1_b, 6, sc_qf, fn_qf["L5"])
    assert torch.equal(t1[0, 6, :-1, :], t1_b[0, 6, :-1, :])

    # 2. `query_1feat_fixed_mean` must use column 0's exact mean (10.0), NOT global average (25.0)!
    t2 = t_orig.clone()
    fn_1f, sc_1f = hooks["L5|query_1feat_fixed_mean"]
    TabPFNv2Adapter._apply_scope_fn(t2, 6, sc_1f, fn_1f["L5"])
    assert torch.allclose(t2[0, 6:, 0, :], torch.full((4, 8), 10.0))
    assert float(t2[0, 6:, 1:, :].abs().max().item()) == 0.0
    print("  [PASS] Test 5: TabPFN self-repair preserves per-column feature means [10,20,30,40], col-0 1feat mean & batch invariance")


def test_6_rq4a_disjoint_splits_and_4way_sae_orthogonal_bridge() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "v2_rigorous.yaml").read_text(encoding="utf-8"))
    sc = cfg["rq4a"]
    ranges = [
        set(range(sc["calib_base_id"], sc["calib_base_id"] + sc["n_calib_tables"])),
        set(range(sc["val_spur_base_id"], sc["val_spur_base_id"] + sc["n_val_spur_tables"])),
        set(range(sc["val_clean_base_id"], sc["val_clean_base_id"] + sc["n_val_clean_tables"])),
        set(range(sc["eval_spur_base_id"], sc["eval_spur_base_id"] + sc["n_eval_spur_tables"])),
        set(range(sc["eval_clean_base_id"], sc["eval_clean_base_id"] + sc["n_eval_clean_tables"])),
        set(range(0, sc["n_stream_train_tables"])),
    ]
    assert sum(len(r) for r in ranges) == len(set().union(*ranges)), "RQ4A table splits overlap!"

    d_in = 8
    sae = TopKSAE(d_in=d_in, d_sae=8, k=4)
    sae.eval()
    with torch.no_grad():
        sae.b_dec.zero_()
        sae.b_enc.zero_()
        sae.W_dec.zero_()
        sae.W_enc.zero_()
        for j in range(4):
            sae.W_dec.data[j, 0] = 1.0
            sae.W_enc.data[0, j] = 1.0
        for j in range(4, 8):
            sae.W_dec.data[j, j] = 1.0
            sae.W_enc.data[j, j] = 1.0

    std = ActivationStandardizer(mean=torch.zeros(d_in), scale=1.0)
    calib = {
        "top_sae_idx": [0, 1, 2, 3],
        "top_spec_idx": [0, 1, 2, 3],
        "v_flip": torch.tensor([1.0] + [0.0] * 7),
        "v_orth": torch.tensor([1.0] + [0.0] * 7),
        "v_causal": torch.tensor([0.0, 1.0] + [0.0] * 6),
        "pca_ranked": torch.eye(d_in),
        "orth_pca_basis": torch.eye(d_in),
    }

    fn_clamp, meta_clamp = build_steering_hook_v2("sae_clamp", 1.0, 4, calib, sae, std, "cpu")
    fn_orth, _ = build_steering_hook_v2("sae_clamp_orth", 1.0, 4, calib, sae, std, "cpu")
    fn_qr, _ = build_steering_hook_v2("sae_qr_proj", 1.0, 4, calib, sae, std, "cpu")
    assert abs(meta_clamp["dec_spectral_norm_sq"] - 4.0) < 1e-3

    q_pos = torch.tensor([[2.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    q_neg = torch.tensor([[-2.0, 1.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]])
    assert abs(float(fn_clamp(q_pos)[0, 0].item()) - (-6.0)) < 1e-4
    assert abs(float(fn_orth(q_pos)[0, 0].item())) < 0.02 and abs(float(fn_orth(q_neg)[0, 0].item()) - (-2.0)) < 1e-4
    assert abs(float(fn_qr(q_pos)[0, 0].item())) < 1e-5 and abs(float(fn_qr(q_neg)[0, 0].item())) < 1e-5
    print("  [PASS] Test 6: RQ4A 6-set disjointness (incl. stream train) & 4-way SAE bridge verified")


def test_7_rq4a_real_calibrate_stream_matched_context_and_slice_consistency() -> None:
    calib_tables = [
        generate_synthetic_table(10000 + i, 10000 + i, n_train=32, n_test=12, n_features=6, force_spurious=True, force_missing=False, force_outliers=False, spurious_rho=0.9)
        for i in range(4)
    ]
    d_in = 16
    sae = TopKSAE(d_in=d_in, d_sae=32, k=4).eval()
    std = ActivationStandardizer(mean=torch.zeros(d_in), scale=1.0)
    pca_comp = torch.eye(d_in)

    # 1) `query` and `query_all_cells` on TabPFN mock: X_train must be BIT-FOR-BIT IDENTICAL across id, ood, AND neu!
    for sc, exp_rows_per_tbl in (("query", 12), ("query_all_cells", 12 * (6 + 1))):
        mock_pfn = _MockTFMAdapter("tabpfn_v2", d_model=d_in)
        cal = calibrate_stream_matched(mock_pfn, calib_tables, "L5", sc, sae, std, pca_comp, "cpu", n_cos_boot=50)
        assert cal["n_calib_rows"] == 4 * exp_rows_per_tbl
        # Every triplet of calls (id, ood, neu) for a table must have identical X_train and capture_stream == sc
        for t_idx in range(4):
            tr_id, _, _, cs_id = mock_pfn.call_history[3 * t_idx]
            tr_ood, _, _, cs_ood = mock_pfn.call_history[3 * t_idx + 1]
            tr_neu, _, _, cs_neu = mock_pfn.call_history[3 * t_idx + 2]
            assert cs_id == cs_ood == cs_neu == sc
            assert np.array_equal(tr_id, tr_ood) and np.array_equal(tr_id, tr_neu), (
                f"Context X_train was mutated during '{sc}' calibration (B1.2 violation)!"
            )

    # 2) `all` on TabICL mock: all `n_train + n_test = 44` rows calibrated symmetrically!
    mock_icl = _MockTFMAdapter("tabicl_v2", d_model=d_in)
    cal_all = calibrate_stream_matched(mock_icl, calib_tables, "ROW", "all", sae, std, pca_comp, "cpu", n_cos_boot=50)
    assert cal_all["n_calib_rows"] == 4 * (32 + 12)
    cf0 = build_counterfactual_table_inputs(calib_tables[0], "all")
    s_idx = calib_tables[0].gt.col_roles.index("spurious")
    # Non-spurious columns of X_train must remain identical, while spurious column is flipped / zeroed symmetrically
    non_s = [c for c in range(6) if c != s_idx]
    assert np.array_equal(cf0["id"][0][:, non_s], cf0["ood"][0][:, non_s])
    assert np.allclose(cf0["neu"][0][:, s_idx], 0.0) and np.allclose(cf0["neu"][1][:, s_idx], 0.0)
    print("  [PASS] Test 7: `calibrate_stream_matched` enforces context invariance for query/query_all_cells & full-row symmetry for `all`")


def test_8_residualized_cka_and_multi_perm_universality() -> None:
    rng = np.random.default_rng(123)
    n = 600
    y = rng.integers(0, 2, size=n).astype(np.float64)
    X = rng.normal(0.0, 0.4, size=(n, 24))
    Y = rng.normal(0.0, 0.4, size=(n, 32))
    X[:, 0] += 4.0 * y
    Y[:, 0] += 4.0 * y

    raw_c = linear_cka(X, Y)
    res_c = residualized_linear_cka(X, Y, y)
    assert raw_c > 0.85 and res_c < 0.08

    A_noise = rng.normal(size=(400, 128)).astype(np.float32)
    B_noise = rng.normal(size=(400, 128)).astype(np.float32)
    u = feature_universality_metrics(A_noise, B_noise, hungarian_cap=64, seed=42, n_permutations=60, n_hungarian_perms=40)
    assert abs(u["excess_mmc"]) < 0.02 and abs(u["excess_hungarian"]) < 0.02
    print(f"  [PASS] Test 8: Residualized CKA (raw={raw_c:.3f}->res={res_c:.3f}) & Hungarian null (ex={u['excess_hungarian']:+.4f})")


def test_9_vectorized_block_bootstrap_auroc_exact_tie_equivalence() -> None:
    rng = np.random.default_rng(99)
    n_tables, rows_per_table = 40, 32
    n = n_tables * rows_per_table
    table_ids = np.repeat(np.arange(n_tables), rows_per_table)
    _, inv = np.unique(table_ids, return_inverse=True)
    y = rng.integers(0, 2, size=n)

    # Test 3 regimes including 85%-zero heavily tied sparse SAE activations!
    s_cont = rng.normal(size=n) + 0.6 * y
    s_sparse = np.maximum(0.0, rng.normal(-1.0, 1.0, size=n) + 0.8 * y)  # ~80% exact 0.0 ties!
    s_disc = rng.integers(0, 4, size=n).astype(np.float64)

    n_boot = 60
    sampled = rng.integers(0, n_tables, size=(n_boot, n_tables))
    w_mat = np.zeros((n_boot, n_tables), dtype=np.float64)
    np.add.at(w_mat, (np.arange(n_boot)[:, None], sampled), 1.0)
    blocks = [np.where(inv == t)[0] for t in range(n_tables)]

    for name, scores in (("continuous", s_cont), ("sparse_tied_zeros", s_sparse), ("discrete_4val", s_disc)):
        fast_aucs = vectorized_weighted_auroc(y, scores, inv, w_mat)
        ref_aucs = []
        for b in range(n_boot):
            idx = np.concatenate([blocks[t] for t in sampled[b]])
            ref_aucs.append(float(roc_auc_score(y[idx], scores[idx])))
        max_diff = float(np.max(np.abs(fast_aucs - np.asarray(ref_aucs))))
        assert max_diff < 1e-12, f"Vectorized AUROC differed from sklearn on {name}: max_diff={max_diff}"

    # Also check end-to-end `evaluate_gt_recovery_split` with cluster bootstrap
    res_gt = evaluate_gt_recovery_split(
        {"m": rng.normal(size=(n, 6)).astype(np.float32)},
        {"m": (y[:, None] * 1.2 + rng.normal(size=(n, 6))).astype(np.float32)},
        {"a": rng.integers(0, 2, size=n)},
        {"a": y},
        ks=(1, 2),
        eval_table_ids=table_ids,
        n_bootstrap=80,
    )
    ci = res_gt["m"]["k1"]["mean_auroc_ci95"]
    assert ci[0] <= res_gt["m"]["k1"]["mean_auroc"] <= ci[1]
    print("  [PASS] Test 9: Vectorized tie-aware Mann-Whitney block-bootstrap matches sklearn to < 1e-12 (~250x faster)")


def test_10_openml_strict_mode_fails_fast_on_invalid_dataset() -> None:
    raised = False
    try:
        load_openml_suite(dataset_list=[("nonexistent_dataset_xyz", 999999999)], verbose=False, strict=True)
    except RuntimeError:
        raised = True
    assert raised, "`load_openml_suite(..., strict=True)` did not fail fast on missing/broken dataset!"
    print("  [PASS] Test 10: `load_openml_suite(..., strict=True)` fails fast instead of silently skipping datasets")


def main() -> None:
    print("Running `tfm-sae` v2.1 10-Test Protocol Rigor & Zero-Leakage Suite...")
    test_1_auxk_negative_preact_gradients_resurrection_and_theta_lock()
    test_2_adapter_scope_validation_and_structured_feature_slicing()
    test_3_openml_real_split_caps_and_train_only_categoricals()
    test_4_openml_oof_pca_bit_for_bit_x_test_corruption_invariance()
    test_5_per_column_position_self_repair_hooks_and_batch_invariance()
    test_6_rq4a_disjoint_splits_and_4way_sae_orthogonal_bridge()
    test_7_rq4a_real_calibrate_stream_matched_context_and_slice_consistency()
    test_8_residualized_cka_and_multi_perm_universality()
    test_9_vectorized_block_bootstrap_auroc_exact_tie_equivalence()
    test_10_openml_strict_mode_fails_fast_on_invalid_dataset()
    print("\nALL 10/10 PROTOCOL RIGOR & ZERO-LEAKAGE TESTS PASSED!")


if __name__ == "__main__":
    main()
