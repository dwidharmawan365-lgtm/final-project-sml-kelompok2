"""Phase 1: Leakage-free V_spec extraction, baseline fertility (Table I),
pairwise Jaccard overlap, and CPU runtime benchmark for Algorithm 1."""
import argparse
import json
import os
import platform
import re
import string
import time
from collections import Counter
from typing import Optional

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import yaml
from huggingface_hub import model_info
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from transformers import AutoTokenizer


def load_nusax_splits(cfg: dict, data_dir: Optional[str] = None):
    iso_to_folder = cfg["dataset"]["iso_to_folder"]
    label_map = cfg["dataset"]["label_map"]
    base_url = cfg["dataset"]["base_url"].rstrip("/")
    splits = {"train": {}, "valid": {}, "test": {}}

    for iso, folder in iso_to_folder.items():
        for sp in ("train", "valid", "test"):
            local_path = os.path.join(data_dir, folder, f"{sp}.csv") if data_dir else None
            src = local_path if (local_path and os.path.exists(local_path)) else f"{base_url}/{folder}/{sp}.csv"
            df = pd.read_csv(src)
            df["label_id"] = df["label"].map(label_map)
            df["lang"] = iso
            splits[sp][iso] = df
    return splits


def compute_fertility(texts, tokenizer) -> float:
    total_subwords, total_words = 0, 0
    for s in texts:
        words = str(s).split()
        total_words += len(words)
        for w in words:
            total_subwords += len(tokenizer.encode(w, add_special_tokens=False))
    return total_subwords / max(total_words, 1)


def extract_v_spec_and_candidates(splits, tokenizer, spm_proto):
    target_langs = list(splits["train"].keys())
    train_chars = set()
    for lang in target_langs:
        for txt in splits["train"][lang]["text"]:
            train_chars.update(str(txt))

    allowed_chars = set(string.printable) | train_chars
    vocab_dict = tokenizer.get_vocab()
    byte_pattern = re.compile(r"^<0x[0-9A-Fa-f]{2}>$")

    core_special_tokens = [
        tokenizer.pad_token,
        tokenizer.cls_token,
        tokenizer.sep_token,
        tokenizer.unk_token,
        tokenizer.mask_token,
    ]
    control_ids = {tokenizer.convert_tokens_to_ids(t) for t in core_special_tokens}

    byte_ids = set()
    single_char_ids = set()
    single_char_records = []
    spm_len = len(spm_proto.pieces)

    for tok_str, tok_id in sorted(vocab_dict.items(), key=lambda x: x[1]):
        if tok_id in control_ids:
            continue
        if byte_pattern.match(tok_str) or (tok_id < spm_len and spm_proto.pieces[tok_id].type == 6):
            byte_ids.add(tok_id)
            continue
        stripped = tok_str.lstrip("\u2581")
        if tok_str == "\u2581" or (len(stripped) == 1 and stripped in allowed_chars):
            single_char_ids.add(tok_id)
            source_flag = (
                "space_marker"
                if tok_str == "\u2581"
                else (
                    "ascii+train"
                    if (stripped in string.printable and stripped in train_chars)
                    else ("ascii_only" if stripped in string.printable else "train_only_non_ascii")
                )
            )
            single_char_records.append(
                {"token_id": tok_id, "token": tok_str, "char": stripped, "rule_source": source_flag}
            )

    v_spec = sorted(control_ids | byte_ids | single_char_ids)
    v_spec_set = set(v_spec)

    fertilities, per_lang_counts, ranked_lists, per_lang_vol = {}, {}, {}, {}
    for lang in target_langs:
        texts_tr = splits["train"][lang]["text"].tolist()
        fertilities[lang] = compute_fertility(texts_tr, tokenizer)
        cnt = Counter()
        total_toks = 0
        for s in texts_tr:
            ids = tokenizer.encode(str(s), add_special_tokens=False)
            total_toks += len(ids)
            for tid in ids:
                if tid not in v_spec_set:
                    cnt[tid] += 1
        per_lang_counts[lang] = cnt
        per_lang_vol[lang] = total_toks
        ranked_lists[lang] = [tid for tid, _ in sorted(cnt.items(), key=lambda x: (-x[1], x[0]))]

    global_counts = Counter()
    for lang in target_langs:
        global_counts.update(per_lang_counts[lang])
    global_freq_ranked = [tid for tid, _ in sorted(global_counts.items(), key=lambda x: (-x[1], x[0]))]
    v_obs = sorted(set().union(*[set(r) for r in ranked_lists.values()]))

    return {
        "v_spec": v_spec,
        "v_spec_set": v_spec_set,
        "control_ids": control_ids,
        "byte_ids": byte_ids,
        "single_char_records": single_char_records,
        "fertilities": fertilities,
        "per_lang_counts": per_lang_counts,
        "per_lang_vol": per_lang_vol,
        "ranked_lists": ranked_lists,
        "global_counts": global_counts,
        "global_freq_ranked": global_freq_ranked,
        "v_obs": v_obs,
        "v_src_sorted": sorted(vocab_dict.values()),
    }


def main(config_path: str, data_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["backbone"]
    revision = cfg["model"]["hf_revision"]

    info = model_info(model_name, revision=revision)
    print(f"HF Model: {model_name} | Commit SHA: {info.sha}")

    tokenizer = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=False)
    spm_proto = sp_pb2.ModelProto()
    with open(tokenizer.vocab_file, "rb") as f:
        spm_proto.ParseFromString(f.read())

    splits = load_nusax_splits(cfg, data_dir=data_dir)
    stats_obj = extract_v_spec_and_candidates(splits, tokenizer, spm_proto)

    v_spec = stats_obj["v_spec"]
    v_obs = stats_obj["v_obs"]
    fertilities = stats_obj["fertilities"]
    ranked_lists = stats_obj["ranked_lists"]
    per_lang_vol = stats_obj["per_lang_vol"]
    target_langs = list(cfg["dataset"]["iso_to_folder"].keys())

    # Export V_spec 161 single-character pieces (Section III-A artifact)
    vspec_json_path = os.path.join(output_dir, "vspec_161_single_chars.json")
    with open(vspec_json_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "v_spec_total": len(v_spec),
                "control_count": len(stats_obj["control_ids"]),
                "byte_fallback_count": len(stats_obj["byte_ids"]),
                "single_char_count": len(stats_obj["single_char_records"]),
                "single_char_pieces": stats_obj["single_char_records"],
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"Saved: {vspec_json_path} (|V_spec|={len(v_spec)}, |V_obs|={len(v_obs)})")

    # Table I: Baseline fertility, |R_l|, weights, and K=2k initial quotas
    k_avail_2k = 2000 - len(v_spec)
    denom_g10 = sum(fertilities[l] ** 1.0 for l in target_langs)
    denom_g15 = sum(fertilities[l] ** 1.5 for l in target_langs)
    denom_g20 = sum(fertilities[l] ** 2.0 for l in target_langs)

    tab1_rows = []
    for lang in sorted(target_langs, key=lambda x: -fertilities[x]):
        w15 = (fertilities[lang] ** 1.5) / denom_g15
        q_fpoap_2k = int(k_avail_2k * w15)
        q_unif_2k = k_avail_2k // len(target_langs)
        tab1_rows.append(
            {
                "ISO": lang,
                "Fertility_Fl": round(fertilities[lang], 4),
                "Observed_Rl": len(ranked_lists[lang]),
                "Train_Subwords": per_lang_vol[lang],
                "w_l_g1.0": round((fertilities[lang] ** 1.0) / denom_g10, 4),
                "w_l_g1.5": round(w15, 4),
                "w_l_g2.0": round((fertilities[lang] ** 2.0) / denom_g20, 4),
                "q0_FPOAP_2k": q_fpoap_2k,
                "q0_Unif_2k": q_unif_2k,
                "Diff_Slots_2k": q_fpoap_2k - q_unif_2k,
            }
        )
    tab1_df = pd.DataFrame(tab1_rows)
    tab1_path = os.path.join(output_dir, "table1_fertility_quotas.csv")
    tab1_df.to_csv(tab1_path, index=False)
    print("\n=== TABLE I: BASELINE FERTILITY & QUOTAS ===")
    print(tab1_df.to_string(index=False))

    # Pairwise Jaccard overlap across R_l
    overlap_mat = pd.DataFrame(index=target_langs, columns=target_langs, dtype=float)
    pair_vals = []
    for i, l1 in enumerate(target_langs):
        s1 = set(ranked_lists[l1])
        for j, l2 in enumerate(target_langs):
            s2 = set(ranked_lists[l2])
            jacc = len(s1 & s2) / len(s1 | s2)
            overlap_mat.loc[l1, l2] = round(jacc, 4)
            if i < j:
                pair_vals.append((l1, l2, jacc))
    overlap_mat.to_csv(os.path.join(output_dir, "pairwise_jaccard_overlap_Rl.csv"))
    pair_vals.sort(key=lambda x: x[2])
    print(
        f"\nMean Pairwise Jaccard Overlap: {np.mean([x[2] for x in pair_vals]):.4f} "
        f"(min {pair_vals[0][0]}-{pair_vals[0][1]}={pair_vals[0][2]:.4f}, "
        f"max {pair_vals[-1][0]}-{pair_vals[-1][1]}={pair_vals[-1][2]:.4f})"
    )

    # CPU runtime benchmark for Algorithm 1 at K=5000
    from src.prune_vocab import allocate_fpoap

    t0 = time.perf_counter()
    for _ in range(100):
        _ = allocate_fpoap(
            v_spec,
            5000,
            ranked_lists,
            fertilities,
            stats_obj["global_freq_ranked"],
            stats_obj["v_src_sorted"],
            gamma=1.5,
        )
    avg_ms = (time.perf_counter() - t0) / 100 * 1000.0
    print(f"CPU Info: {platform.processor()} | Algorithm 1 (K=5k) avg runtime: {avg_ms:.3f} ms (100 runs)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compute baseline fertility, V_spec, and Table I.")
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--data_dir", default="data/nusax")
    parser.add_argument("--output_dir", default="results")
    args = parser.parse_args()
    main(args.config, args.data_dir, args.output_dir)
