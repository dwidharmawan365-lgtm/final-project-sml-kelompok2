"""Standalone hardware profiling (Parameters, Inference VRAM, and 100-pass latency) for Table IV."""
import argparse
import gc
import os
import shutil

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import pandas as pd
import torch
import yaml
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from transformers import AutoTokenizer

from src.compute_fertility import extract_v_spec_and_candidates, load_nusax_splits
from src.prune_vocab import (
    allocate_fpoap,
    allocate_keep_all_observed,
    build_pruned_model_and_tokenizer,
)
from src.train_eval import profile_inference_vram_latency


def main(config_path: str, data_dir: str, output_csv: str, tmp_dir: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU is required for VRAM/latency profiling."

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["backbone"]
    revision = cfg["model"]["hf_revision"]
    ecfg = cfg["evaluation"]
    max_len = cfg["training"]["max_seq_length"]

    splits = load_nusax_splits(cfg, data_dir=data_dir)
    src_tok = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=False)
    spm_proto = sp_pb2.ModelProto()
    with open(src_tok.vocab_file, "rb") as f:
        spm_proto.ParseFromString(f.read())

    st = extract_v_spec_and_candidates(splits, src_tok, spm_proto)
    k_keep_all = len(st["v_spec_set"] | set(st["v_obs"]))
    sample_text = splits["test"]["bug"]["text"].iloc[0]

    budgets = [
        ("Full_Unpruned", 250101, None, True),
        ("Keep_All_Observed", k_keep_all, allocate_keep_all_observed(st["v_spec_set"], set(st["v_obs"])), False),
        ("K=8000", 8000, allocate_fpoap(st["v_spec"], 8000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5), False),
        ("K=5000", 5000, allocate_fpoap(st["v_spec"], 5000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5), False),
        ("K=2000", 2000, allocate_fpoap(st["v_spec"], 2000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5), False),
    ]

    rows = []
    for label, k, sel_ids, is_full in budgets:
        work_dir = os.path.join(tmp_dir, f"prof_{k}")
        model, tok = build_pruned_model_and_tokenizer(
            model_name, revision, src_tok, spm_proto, sel_ids, work_dir, num_labels=3, is_full=is_full
        )
        model.to(device)
        emb_m = round((251000 if is_full else k) * 768 / 1e6, 2)
        tot_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
        inf_vram, inf_lat = profile_inference_vram_latency(
            model,
            tok,
            sample_text,
            device,
            n_warmup=ecfg["latency_warmup_passes"],
            n_bench=ecfg["latency_timed_passes"],
            max_len=max_len,
        )
        rows.append(
            {
                "Label": label,
                "Budget_K": k,
                "Emb_Params_M": emb_m,
                "Total_Params_M": tot_m,
                "Peak_Inf_VRAM_MB": inf_vram,
                "Inf_Latency_ms": inf_lat,
                "GPU": torch.cuda.get_device_name(0),
            }
        )
        del model, tok
        gc.collect()
        torch.cuda.empty_cache()
        shutil.rmtree(work_dir, ignore_errors=True)

    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_csv) or ".", exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(df.to_string(index=False))
    print(f"Saved: {output_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Profile inference VRAM & latency by budget.")
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--data_dir", default="data/nusax")
    parser.add_argument("--output", default="results/hardware_profile_L4.csv")
    parser.add_argument("--tmp_dir", default="/tmp/fpoap_prof_tmp")
    args = parser.parse_args()
    main(args.config, args.data_dir, args.output, args.tmp_dir)
