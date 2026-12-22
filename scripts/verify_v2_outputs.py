"""Automated Schema, Provenance, Zero-Leakage & Consistency Verifier for `outputs/v2_rigorous/`.

Enforces every P0/P1 acceptance criterion from both `paper_code_output_audit.md` and
`v2_notes_code_readiness_audit.md` (B1-B6).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys


def _read_csv(p: Path) -> list[dict[str, str]]:
    with p.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def verify_v2_directory(
    out_dir: Path,
    expect_full_grid: bool = True,
    allow_dirty_git: bool = False,
    require_rq4b: bool = False,
) -> None:
    errors: list[str] = []

    def _check_prov(prov: dict, stage_name: str) -> None:
        if not allow_dirty_git and expect_full_grid and prov.get("git_dirty", True):
            errors.append(
                f"{stage_name} provenance indicates dirty git working tree ({prov.get('git_dirty_file_count')} dirty files); "
                "commit all v2 changes cleanly before running canonical benchmarks."
            )

    # 1. RQ1 verification
    rq1_manifest_p = out_dir / "rq1" / "rq1_v2_manifest.json"
    rq1_csv_p = out_dir / "rq1" / "rq1_v2_summary_table.csv"
    if not rq1_manifest_p.exists() or not rq1_csv_p.exists():
        errors.append("Missing RQ1 v2 manifest or summary CSV.")
    else:
        m1 = json.loads(rq1_manifest_p.read_text(encoding="utf-8"))
        _check_prov(m1.get("provenance", {}), "RQ1")
        rows1 = _read_csv(rq1_csv_p)
        if m1["counts"]["n_total_csv_rows"] != len(rows1):
            errors.append(f"RQ1 CSV row count mismatch: manifest={m1['counts']['n_total_csv_rows']} vs csv={len(rows1)}")
        if expect_full_grid and m1["counts"]["n_trained_sae_runs"] != 540:
            errors.append(f"Expected 540 trained SAE runs in full grid, got {m1['counts']['n_trained_sae_runs']}")
        bad_relu = [r for r in rows1 if r["method"] == "relu_l1" and int(r["k"]) != 0]
        if bad_relu:
            errors.append("Found ReLU-L1 rows mislabeled with non-zero hard k!")

    # 2. RQ2 verification (per-position feature mean B3 + exact RQ2A/RQ2B counts B6)
    rq2_p = out_dir / "rq2" / "rq2_v2_results.json"
    if not rq2_p.exists():
        errors.append("Missing RQ2 v2 JSON.")
    else:
        d2 = json.loads(rq2_p.read_text(encoding="utf-8"))
        _check_prov(d2.get("provenance", {}), "RQ2")
        cfg2 = d2["provenance"]["config_snapshot"]
        sr_models = {r["model"] for r in d2["rq2_self_repair"]}
        if sr_models != {"tabpfn_v2", "tabicl_v2"}:
            errors.append(f"RQ2 self-repair must include both tabpfn_v2 and tabicl_v2, got {sr_models}")
        for r in d2["rq2_self_repair"]:
            if not str(r["baseline_source"]).startswith("per_position_fixed_train_tables_"):
                errors.append(f"Self-repair row does not use per-position fixed training mean: {r}")
                break
            if r["model"] == "tabpfn_v2" and (len(r.get("feature_mean_shape", [])) != 2 or r["feature_mean_shape"][0] < 2):
                errors.append(f"TabPFN self-repair feature_mean_shape is not 2D per-column [C, d]: {r.get('feature_mean_shape')}")
                break

        exp_layers_total = sum(len(cfg2["models"][m]["layers"]) for m in ("tabpfn_v2", "tabicl_v2") if cfg2["models"][m].get("enabled", True))
        exp_patch_rows = exp_layers_total * len(cfg2["rq2"]["ks"]) * 2
        if len(d2["rq2a_patching"]) != exp_patch_rows:
            errors.append(f"RQ2A patching row count mismatch: got {len(d2['rq2a_patching'])}, expected {exp_patch_rows}")
        if d2["rq2a_patching"] and "patch_erank" not in d2["rq2a_patching"][0]:
            errors.append("RQ2A missing exact patched-table geometry (`patch_erank` / `patch_pr`).")

        cfg_units = int(cfg2["rq2"]["ablation"]["n_units"])
        exp_ab_keys = {f"{m}_{l}" for m, ls in cfg2["rq2"]["ablation"]["layers"].items() for l in ls}
        if set(d2["rq2b_ablation"].keys()) != exp_ab_keys:
            errors.append(f"RQ2B target keys mismatch: got {set(d2['rq2b_ablation'].keys())} vs expected {exp_ab_keys}")
        for k_ab, ab in d2["rq2b_ablation"].items():
            if "random_sparse_matched" not in ab["methods"]:
                errors.append(f"RQ2B {k_ab} missing `random_sparse_matched` energy control.")
            if ab["methods"]["pca"]["n_units"] != cfg_units:
                errors.append(f"RQ2B {k_ab} config/output drift: pca n_units={ab['methods']['pca']['n_units']} != {cfg_units}")

    # 3. RQ3 verification (eval+full geometry + stratified probe + residualized CKA + multi-perm Hungarian null)
    rq3_p = out_dir / "rq3" / "rq3_v2_results.json"
    if not rq3_p.exists():
        errors.append("Missing RQ3 v2 JSON.")
    else:
        d3 = json.loads(rq3_p.read_text(encoding="utf-8"))
        _check_prov(d3.get("provenance", {}), "RQ3")
        for req_k in ("intrinsic_geometry_eval_400_tables", "intrinsic_geometry_full_2000_tables", "cka", "latent_universality", "probe_sampling"):
            if req_k not in d3:
                errors.append(f"RQ3 missing key: {req_k}")
        if "label_and_logit_residualized_linear_cka" not in d3.get("cka", {}):
            errors.append("RQ3 missing residualized CKA control.")
        for pair_item in d3.get("latent_universality", []):
            for mn, met in pair_item["metrics"].items():
                if "null_hungarian_corr" not in met or "excess_hungarian" not in met:
                    errors.append(f"RQ3 {mn} missing Hungarian permutation null.")

    # 4. RQ4A verification (stream-matched basis B1 + per-table selected metrics B6 + exact grid count)
    rq4a_p = out_dir / "rq4a" / "rq4a_v2_results.json"
    if not rq4a_p.exists():
        errors.append("Missing RQ4A v2 JSON.")
    else:
        d4a = json.loads(rq4a_p.read_text(encoding="utf-8"))
        _check_prov(d4a.get("provenance", {}), "RQ4A")
        cfg4a = d4a["provenance"]["config_snapshot"]["rq4a"]
        n_tgts = len(cfg4a["targets"])
        cfgs_per_tgt = 1 + 2 * len(cfg4a["alphas_single"]) + 7 * len(cfg4a["m_units"]) * len(cfg4a["alphas_multi"])
        if d4a.get("n_full_val_grid_rows") != n_tgts * cfgs_per_tgt:
            errors.append(
                f"RQ4A validation grid count mismatch: got {d4a.get('n_full_val_grid_rows')}, expected {n_tgts * cfgs_per_tgt}"
            )
        for tk, ent in d4a.get("entanglement", {}).items():
            _, _, sc = tk.split("|")
            if "cos_flip_causal_ci95" not in ent:
                errors.append(f"RQ4A {tk} missing bootstrap CI for cosine alignment.")
            if ent.get("basis_stream") != sc:
                errors.append(f"RQ4A {tk} basis_stream mismatch (B1): basis_stream={ent.get('basis_stream')} != scope={sc}")
        if len(d4a.get("per_table_selected_test_metrics", {})) != n_tgts:
            errors.append("RQ4A missing `per_table_selected_test_metrics` for one or more targets.")
        methods_seen = {r["method"] for r in d4a.get("val_selected_test_rows", [])}
        for req_m in ("unsteered", "mean_diff", "pca", "sae_clamp", "sae_clamp_orth", "sae_qr_proj", "random_subspace_proj"):
            if req_m not in methods_seen:
                errors.append(f"RQ4A missing required method '{req_m}' in validation-selected test rows.")

    # 5. RQ4B verification (strict dataset counts across ALL seeds B5)
    rq4b_p = out_dir / "rq4b" / "rq4b_v2_results.json"
    if require_rq4b and not rq4b_p.exists():
        errors.append("Missing mandatory RQ4B v2 JSON.")
    if rq4b_p.exists():
        d4b = json.loads(rq4b_p.read_text(encoding="utf-8"))
        _check_prov(d4b.get("provenance", {}), "RQ4B")
        max_tr = int(d4b["protocol"]["max_train"])
        max_te = int(d4b["protocol"]["max_test"])
        n_exp_ds = int(d4b["protocol"]["n_expected_datasets"])
        if expect_full_grid and n_exp_ds != 12:
            errors.append(f"RQ4B expected 12 datasets in full grid, got {n_exp_ds}")
        all_s = d4b.get("datasets_all_seeds_sizes", {})
        if len(all_s) != len(d4b["protocol"]["split_seeds"]):
            errors.append("RQ4B missing seed entries in `datasets_all_seeds_sizes`.")
        for s_key, ds_list in all_s.items():
            if len(ds_list) != n_exp_ds:
                errors.append(f"RQ4B seed {s_key} has {len(ds_list)} datasets, expected {n_exp_ds}")
            for ds in ds_list:
                if ds["n_train"] > max_tr or ds["n_test"] > max_te:
                    errors.append(f"RQ4B seed {s_key} cap violated for {ds['name']}: tr={ds['n_train']}>{max_tr} or te={ds['n_test']}>{max_te}")
        for csv_name in ("rq4b_v2_per_split_geometry.csv", "rq4b_v2_per_split_patching.csv", "rq4b_v2_per_dataset_5seed_mean.csv", "rq4b_v2_layer_summary.csv"):
            cp = out_dir / "rq4b" / csv_name
            if not cp.exists() or len(_read_csv(cp)) == 0:
                errors.append(f"RQ4B missing or empty CSV: {csv_name}")

    if errors:
        print("v2 OUTPUT VERIFICATION FAILED:")
        for e in errors:
            print(f"  [ERROR] {e}")
        sys.exit(1)

    print(f"[PASS] All verified v2 output artifacts in {out_dir} passed schema, provenance, zero-leakage & B1-B6 consistency checks!")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out_dir", type=str, default="outputs/v2_rigorous")
    parser.add_argument("--smoke", action="store_true", help="Allow partial grid counts & dirty git during local smoke tests")
    parser.add_argument("--allow_dirty", action="store_true", help="Allow uncommitted git changes during local test runs")
    parser.add_argument("--require_rq4b", action="store_true", help="Require RQ4B artifacts to be present")
    args = parser.parse_args()
    verify_v2_directory(
        Path(args.out_dir),
        expect_full_grid=not args.smoke,
        allow_dirty_git=(args.smoke or args.allow_dirty),
        require_rq4b=(args.require_rq4b or not args.smoke),
    )


if __name__ == "__main__":
    main()
