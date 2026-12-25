"""Phase 3: Table II & III aggregation, stratified paired bootstrap (B=10,000),
5-seed paired t-tests, Holm-Bonferroni adjustment, Jaccard d_J, fragmentation-error
correlation/quartiles, sentiment lexicon retention audit, and verified regression export."""
import argparse
import glob
import os

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import yaml
from scipy import stats
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from sklearn.metrics import confusion_matrix, f1_score
from transformers import AutoTokenizer

from src.compute_fertility import extract_v_spec_and_candidates, load_nusax_splits
from src.prune_vocab import (
    allocate_fpoap,
    allocate_global_freq,
    allocate_uniform,
)

METHOD_ORDER = [
    "Full_Unpruned",
    "Keep_All_Observed",
    "Global_Freq",
    "VolWeight_SinglePass",
    "Uniform",
    "FPOAP_g1.5",
    "Abl_FPOAP_g1.0",
    "Abl_FPOAP_g2.0",
    "Abl_Order_Asc",
    "Abl_Order_Rand",
    "Abl_SinglePass_Fair",
]

DESC_FERT_LANGS = ["bug", "mad", "sun", "ban", "ace", "jav", "bbc", "min", "bjn", "nij"]


def holm_bonferroni(p_vals):
    m = len(p_vals)
    indexed = sorted(enumerate(p_vals), key=lambda x: x[1])
    adj = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        running_max = max(running_max, min(1.0, p * (m - rank)))
        adj[orig_idx] = round(running_max, 4)
    return adj


def majority_vote_preds(preds_dir, method, budget_k, seeds):
    arr = np.stack(
        [np.load(os.path.join(preds_dir, f"preds_{method}_K{budget_k}_s{s}.npy")) for s in seeds],
        axis=0,
    )
    mv = stats.mode(arr, axis=0, keepdims=False).mode
    return arr, mv


def paired_bootstrap_f1(y_gold, pred_a, pred_b, n_boot=10000, rng_seed=42):
    rng = np.random.default_rng(rng_seed)

    def avg_lang_f1(p):
        return np.mean(
            [f1_score(y_gold[i * 400 : (i + 1) * 400], p[i * 400 : (i + 1) * 400], average="macro") * 100.0 for i in range(10)]
        )

    obs_diff = avg_lang_f1(pred_a) - avg_lang_f1(pred_b)
    diffs = np.empty(n_boot)
    for b in range(n_boot):
        f1_a_l, f1_b_l = [], []
        for i in range(10):
            idx = rng.integers(0, 400, size=400) + i * 400
            f1_a_l.append(f1_score(y_gold[idx], pred_a[idx], average="macro") * 100.0)
            f1_b_l.append(f1_score(y_gold[idx], pred_b[idx], average="macro") * 100.0)
        diffs[b] = np.mean(f1_a_l) - np.mean(f1_b_l)
    ci_lo, ci_hi = np.percentile(diffs, [2.5, 97.5])
    p_val = float(np.mean(np.abs(diffs - np.mean(diffs)) >= abs(obs_diff)))
    return round(obs_diff, 3), round(ci_lo, 3), round(ci_hi, 3), round(p_val, 4)


def main(config_path: str, data_dir: str, results_dir: str) -> None:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    preds_dir = os.path.join(results_dir, "predictions")
    stats_out = os.path.join(results_dir, "stats")
    os.makedirs(stats_out, exist_ok=True)

    orig_order = list(cfg["dataset"]["iso_to_folder"].keys())
    seeds = cfg["training"]["seeds"]
    n_boot = cfg["evaluation"]["bootstrap_resamples"]

    merged_path = os.path.join(results_dir, "all_runs_5seeds_L4.csv")
    if os.path.exists(merged_path):
        df_raw = pd.read_csv(merged_path)
    else:
        shard_files = sorted(glob.glob(os.path.join(results_dir, "results_5seeds_Shard_*.csv")))
        assert shard_files, f"No merged CSV or shard CSVs found in {results_dir}"
        df_raw = pd.concat([pd.read_csv(f) for f in shard_files], ignore_index=True)
        df_raw = df_raw[df_raw["Seed"].isin(seeds)].drop_duplicates(
            subset=["Budget_K", "Method", "Seed"], keep="last"
        ).reset_index(drop=True)
        df_raw.to_csv(merged_path, index=False)

    # 1. Table II summary
    summary_rows = []
    for (budget_k, method), grp in df_raw.groupby(["Budget_K", "Method"]):
        lang_means = [grp[f"F1_{l}"].mean() for l in orig_order]
        summary_rows.append(
            {
                "Budget_K": budget_k,
                "Method": method,
                "Method_Rank": METHOD_ORDER.index(method) if method in METHOD_ORDER else 99,
                "N_Seeds": len(grp),
                "Emb_Total_M": f"{grp['Emb_Params_M'].iloc[0]:.2f} / {grp['Total_Params_M'].iloc[0]:.2f}",
                "Eta_K": grp["Eta_K"].iloc[0],
                "Post_Fert": f"{grp['Mean_Post_Fertility'].iloc[0]:.4f}",
                "Val_F1": f"{grp['Val_MacroF1'].mean():.2f} ± {grp['Val_MacroF1'].std(ddof=1):.2f}",
                "Test_F1": f"{grp['Test_MacroF1'].mean():.2f} ± {grp['Test_MacroF1'].std(ddof=1):.2f}",
                "Gap_SeedMean": f"{grp['Seed_Fairness_Gap'].mean():.2f} ± {grp['Seed_Fairness_Gap'].std(ddof=1):.2f}",
                "Gap_OfMeans": round(max(lang_means) - min(lang_means), 2),
                "Train_VRAM_MB": round(grp["Peak_Train_VRAM_MB"].mean(), 1),
                "Inf_VRAM_MB": round(grp["Peak_Inf_VRAM_MB"].mean(), 1),
                "Inf_Lat_ms": f"{grp['Inf_Latency_ms'].mean():.2f} ± {grp['Inf_Latency_ms'].std(ddof=1):.2f}",
            }
        )
    tab2_df = pd.DataFrame(summary_rows).sort_values(["Budget_K", "Method_Rank"]).drop(columns=["Method_Rank"])
    tab2_df.to_csv(os.path.join(stats_out, "table2_main_summary.csv"), index=False)
    print("=== TABLE II SUMMARY ===")
    print(tab2_df.to_string(index=False))

    # 2. Table III per-language Mean ± SD (descending baseline fertility)
    tab3_rows = []
    for lang in DESC_FERT_LANGS:
        row = {"ISO": lang}
        for (k, m), grp in df_raw.groupby(["Budget_K", "Method"]):
            if m.startswith("Abl_"):
                continue
            row[f"K{k}_{m}"] = f"{grp[f'F1_{lang}'].mean():.2f} ± {grp[f'F1_{lang}'].std(ddof=1):.2f}"
        tab3_rows.append(row)
    pd.DataFrame(tab3_rows).to_csv(os.path.join(results_dir, "per_language_f1.csv"), index=False)

    # 3. Statistical tests (requires predictions/*.npy)
    splits = load_nusax_splits(cfg, data_dir=data_dir)
    y_true = np.concatenate([splits["test"][l]["label_id"].values for l in orig_order])
    all_test_texts = sum([splits["test"][l]["text"].astype(str).tolist() for l in orig_order], [])
    lang_list = sum([[l] * len(splits["test"][l]) for l in orig_order], [])

    full_pred_check = os.path.join(preds_dir, f"preds_Full_Unpruned_K250101_s{seeds[0]}.npy")
    if not os.path.exists(full_pred_check):
        print(f"\n[INFO] Per-seed prediction files not found in {preds_dir}; skipping bootstrap & error audit.")
        return

    comparisons = [
        (2000, "FPOAP_g1.5", "Uniform"),
        (2000, "FPOAP_g1.5", "Global_Freq"),
        (2000, "FPOAP_g1.5", "VolWeight_SinglePass"),
        (5000, "FPOAP_g1.5", "Uniform"),
        (5000, "FPOAP_g1.5", "Global_Freq"),
        (5000, "FPOAP_g1.5", "VolWeight_SinglePass"),
        (5000, "FPOAP_g1.5", "Abl_SinglePass_Fair"),
        (5000, "FPOAP_g1.5", "Abl_FPOAP_g1.0"),
        (5000, "FPOAP_g1.5", "Abl_Order_Asc"),
        (8000, "FPOAP_g1.5", "Uniform"),
        (8000, "FPOAP_g1.5", "Global_Freq"),
        (8000, "FPOAP_g1.5", "VolWeight_SinglePass"),
    ]

    stat_rows = []
    for k, m_a, m_b in comparisons:
        df_a = df_raw[(df_raw["Budget_K"] == k) & (df_raw["Method"] == m_a)][["Seed", "Test_MacroF1"]]
        df_b = df_raw[(df_raw["Budget_K"] == k) & (df_raw["Method"] == m_b)][["Seed", "Test_MacroF1"]]
        paired = pd.merge(df_a, df_b, on="Seed", suffixes=("_a", "_b")).sort_values("Seed")
        diff_seeds = paired["Test_MacroF1_a"].values - paired["Test_MacroF1_b"].values
        _, p_t = stats.ttest_rel(paired["Test_MacroF1_a"].values, paired["Test_MacroF1_b"].values)
        se = np.std(diff_seeds, ddof=1) / np.sqrt(len(diff_seeds))
        t_crit = stats.t.ppf(0.975, df=len(diff_seeds) - 1)
        ci_lo, ci_hi = np.mean(diff_seeds) - t_crit * se, np.mean(diff_seeds) + t_crit * se

        _, mv_a = majority_vote_preds(preds_dir, m_a, k, seeds)
        _, mv_b = majority_vote_preds(preds_dir, m_b, k, seeds)
        b_diff, b_lo, b_hi, p_boot = paired_bootstrap_f1(y_true, mv_a, mv_b, n_boot=n_boot)
        stat_rows.append(
            {
                "Budget_K": k,
                "Comparison": f"{m_a} vs {m_b}",
                "Seed_Mean_Diff": round(float(np.mean(diff_seeds)), 3),
                "Seed_95CI": f"[{ci_lo:.2f}, {ci_hi:.2f}]",
                "t_pval_raw": round(float(p_t), 4),
                "Boot_Diff": b_diff,
                "Boot_95CI": f"[{b_lo:.2f}, {b_hi:.2f}]",
                "Boot_pval_raw": p_boot,
            }
        )

    stat_df = pd.DataFrame(stat_rows)
    stat_df["t_pval_Holm"] = holm_bonferroni(stat_df["t_pval_raw"].tolist())
    stat_df["Boot_pval_Holm"] = holm_bonferroni(stat_df["Boot_pval_raw"].tolist())
    stat_df.to_csv(os.path.join(stats_out, "statistical_tests_holm_bonferroni.csv"), index=False)
    print("\n=== STATISTICAL TESTS (PAIRED T-TEST + BOOTSTRAP + HOLM-BONFERRONI) ===")
    print(stat_df.to_string(index=False))

    # 4. Fragmentation vs error correlation & verified regressions at K=2000
    src_tok = AutoTokenizer.from_pretrained(cfg["model"]["backbone"], revision=cfg["model"]["hf_revision"], use_fast=False)
    spm_proto = sp_pb2.ModelProto()
    with open(src_tok.vocab_file, "rb") as f:
        spm_proto.ParseFromString(f.read())
    st = extract_v_spec_and_candidates(splits, src_tok, spm_proto)

    vocabs_2k = {
        "Global_Freq": set(allocate_global_freq(st["v_spec"], 2000, st["global_freq_ranked"], st["v_src_sorted"])),
        "Uniform": set(allocate_uniform(st["v_spec"], 2000, st["ranked_lists"], st["global_freq_ranked"], st["v_src_sorted"])),
        "FPOAP_g1.5": set(allocate_fpoap(st["v_spec"], 2000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5)),
    }

    _, mv_full = majority_vote_preds(preds_dir, "Full_Unpruned", 250101, seeds)
    frag_rows = []
    for m_label, kept_set in vocabs_2k.items():
        _, mv_m = majority_vote_preds(preds_dir, m_label, 2000, seeds)
        cm = confusion_matrix(y_true, mv_m, labels=[0, 1, 2])
        pd.DataFrame(cm, index=["Gold_Neg", "Gold_Neu", "Gold_Pos"], columns=["Pred_Neg", "Pred_Neu", "Pred_Pos"]).to_csv(
            os.path.join(stats_out, f"confusion_matrix_K2000_{m_label}.csv")
        )
        pruned_frac = np.array(
            [
                sum(1 for tid in src_tok.encode(txt, add_special_tokens=False) if tid not in kept_set)
                / max(len(src_tok.encode(txt, add_special_tokens=False)), 1)
                for txt in all_test_texts
            ]
        )
        is_err = (mv_m != y_true).astype(int)
        is_reg = ((mv_full == y_true) & (mv_m != y_true)).astype(int)
        r_err, p_err = stats.pointbiserialr(pruned_frac, is_err)
        r_reg, p_reg = stats.pointbiserialr(pruned_frac, is_reg)
        bins = pd.qcut(pruned_frac, q=4, labels=["Q1 (Low Frag)", "Q2", "Q3", "Q4 (High Frag)"])
        q_rates = pd.DataFrame({"bin": bins, "err": is_err, "reg": is_reg}).groupby("bin", observed=False).mean() * 100
        print(f"\n[{m_label} K=2k] Error r={r_err:.4f} (p={p_err:.4g}) | Regression r={r_reg:.4f} (p={p_reg:.4g})")
        for b_name, r_val in q_rates.iterrows():
            frag_rows.append(
                {
                    "Method": m_label,
                    "Quartile": b_name,
                    "Error_Rate_Pct": round(r_val["err"], 2),
                    "Regression_Rate_Pct": round(r_val["reg"], 2),
                }
            )
    pd.DataFrame(frag_rows).to_csv(os.path.join(stats_out, "error_vs_fragmentation_K2000.csv"), index=False)

    # Export verified FPOAP 2k regressions
    _, mv_fp2k = majority_vote_preds(preds_dir, "FPOAP_g1.5", 2000, seeds)
    err_idx = np.where((mv_full == y_true) & (mv_fp2k != y_true))[0]
    inv_lbl = {0: "Negative", 1: "Neutral", 2: "Positive"}
    pd.DataFrame(
        [
            {
                "idx": int(i),
                "lang": lang_list[i],
                "text": all_test_texts[i],
                "gold": inv_lbl[int(y_true[i])],
                "pred_full": inv_lbl[int(mv_full[i])],
                "pred_fpoap_2k": inv_lbl[int(mv_fp2k[i])],
            }
            for i in err_idx
        ]
    ).to_csv(os.path.join(stats_out, "verified_error_cases_full_ok_fpoap2k_wrong.csv"), index=False)
    print(f"\nSaved {len(err_idx)} verified regression cases to {stats_out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run statistical tests and quantitative error audit.")
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--data_dir", default="data/nusax")
    parser.add_argument("--results_dir", default="results")
    args = parser.parse_args()
    main(args.config, args.data_dir, args.results_dir)
