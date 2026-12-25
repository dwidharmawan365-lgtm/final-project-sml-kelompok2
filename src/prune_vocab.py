"""Algorithm 1 (FPOAP), sub-observed allocation baselines, controlled ablations,
wire-level Protocol Buffer spm.model surgery, and embedding matrix slicing."""
import argparse
import json
import os
import shutil

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import torch
import yaml
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.compute_fertility import extract_v_spec_and_candidates, load_nusax_splits


def fill_leftover_by_global_freq(selected, target_k, global_freq_ranked, v_src_sorted):
    """Fill residual slots with highest-frequency observed tokens from V_obs."""
    for tid in global_freq_ranked:
        if len(selected) >= target_k:
            break
        selected.add(tid)
    if len(selected) < target_k:
        for tid in v_src_sorted:
            if len(selected) >= target_k:
                break
            selected.add(tid)
    assert len(selected) == target_k, f"Vocab size {len(selected)} != {target_k}"
    return sorted(selected)


def allocate_keep_all_observed(v_spec_set, v_obs_set):
    return sorted(v_spec_set | v_obs_set)


def allocate_global_freq(v_spec, target_k, global_freq_ranked, v_src_sorted):
    return fill_leftover_by_global_freq(set(v_spec), target_k, global_freq_ranked, v_src_sorted)


def allocate_uniform(v_spec, target_k, ranked_lists, global_freq_ranked, v_src_sorted):
    selected = set(v_spec)
    langs = sorted(ranked_lists.keys())
    ptr = {l: 0 for l in langs}
    while len(selected) < target_k and any(ptr[l] < len(ranked_lists[l]) for l in langs):
        delta_k = target_k - len(selected)
        step = max(1, delta_k // len(langs))
        for l in langs:
            if len(selected) >= target_k:
                break
            added = 0
            while added < step and ptr[l] < len(ranked_lists[l]) and len(selected) < target_k:
                cand = ranked_lists[l][ptr[l]]
                ptr[l] += 1
                if cand not in selected:
                    selected.add(cand)
                    added += 1
    return fill_leftover_by_global_freq(selected, target_k, global_freq_ranked, v_src_sorted)


def allocate_fpoap(
    v_spec,
    target_k,
    ranked_lists,
    fertilities,
    global_freq_ranked,
    v_src_sorted,
    gamma=1.5,
    order="descending",
    order_seed=42,
):
    selected = set(v_spec)
    langs = list(ranked_lists.keys())
    if order == "descending":
        langs.sort(key=lambda x: (-fertilities[x], x))
    elif order == "ascending":
        langs.sort(key=lambda x: (fertilities[x], x))
    elif order == "random":
        rng = np.random.default_rng(order_seed)
        rng.shuffle(langs)
    else:
        raise ValueError(f"Unknown order: {order}")

    denom = sum(fertilities[l] ** gamma for l in langs)
    weights = {l: (fertilities[l] ** gamma) / denom for l in langs}
    ptr = {l: 0 for l in langs}

    while len(selected) < target_k and any(ptr[l] < len(ranked_lists[l]) for l in langs):
        delta_k = target_k - len(selected)
        for l in langs:
            if len(selected) >= target_k:
                break
            step = max(1, int(delta_k * weights[l]))
            added = 0
            while added < step and ptr[l] < len(ranked_lists[l]) and len(selected) < target_k:
                cand = ranked_lists[l][ptr[l]]
                ptr[l] += 1
                if cand not in selected:
                    selected.add(cand)
                    added += 1
    return fill_leftover_by_global_freq(selected, target_k, global_freq_ranked, v_src_sorted)


def allocate_vol_weighted_single_pass_fair(
    v_spec, target_k, ranked_lists, per_lang_vol, global_freq_ranked, v_src_sorted
):
    selected = set(v_spec)
    k_avail = target_k - len(v_spec)
    tot_vol = sum(per_lang_vol.values())
    for l in ranked_lists.keys():
        q_l = int(k_avail * (per_lang_vol[l] / tot_vol))
        selected.update(ranked_lists[l][:q_l])
    return fill_leftover_by_global_freq(selected, target_k, global_freq_ranked, v_src_sorted)


def allocate_single_pass_fertility_fair(
    v_spec, target_k, ranked_lists, fertilities, global_freq_ranked, v_src_sorted, gamma=1.5
):
    selected = set(v_spec)
    k_avail = target_k - len(v_spec)
    denom = sum(fertilities[l] ** gamma for l in ranked_lists.keys())
    for l in ranked_lists.keys():
        w_l = (fertilities[l] ** gamma) / denom
        q_l = int(k_avail * w_l)
        selected.update(ranked_lists[l][:q_l])
    return fill_leftover_by_global_freq(selected, target_k, global_freq_ranked, v_src_sorted)


def compute_sharing_multiplier(selected_ids, v_spec_len, ranked_lists) -> float:
    k_avail = len(selected_ids) - v_spec_len
    sel_set = set(selected_ids)
    total_cov = sum(len(sel_set & set(r)) for r in ranked_lists.values())
    return total_cov / max(k_avail, 1)


def _remap_post_processor(obj, old_to_new):
    if isinstance(obj, dict):
        if "special_tokens" in obj and isinstance(obj["special_tokens"], dict):
            for sp_v in obj["special_tokens"].values():
                if isinstance(sp_v, dict) and "ids" in sp_v:
                    sp_v["ids"] = [old_to_new[i] for i in sp_v["ids"] if i in old_to_new]
        for v in obj.values():
            _remap_post_processor(v, old_to_new)
    elif isinstance(obj, list):
        for item in obj:
            _remap_post_processor(item, old_to_new)


def build_pruned_model_and_tokenizer(
    model_name: str,
    hf_revision: str,
    src_tokenizer,
    spm_proto_orig,
    selected_ids,
    work_dir: str,
    num_labels: int = 3,
    is_full: bool = False,
):
    """Deterministic wire-level spm.model + tokenizer.json surgery and embedding slicing."""
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, revision=hf_revision, num_labels=num_labels
    ).float()
    if is_full:
        return model, src_tokenizer

    sorted_ids = sorted(selected_ids)
    old_to_new = {old_id: new_id for new_id, old_id in enumerate(sorted_ids)}
    spm_piece_count = len(spm_proto_orig.pieces)

    if os.path.exists(work_dir):
        shutil.rmtree(work_dir)
    os.makedirs(work_dir, exist_ok=True)

    src_tokenizer.save_pretrained(work_dir)

    # 1) Slice serialized spm.model at Protocol Buffer level
    new_proto = sp_pb2.ModelProto()
    new_proto.CopyFrom(spm_proto_orig)
    del new_proto.pieces[:]
    for tid in sorted_ids:
        if tid < spm_piece_count:
            new_proto.pieces.append(spm_proto_orig.pieces[tid])

    for attr_name, tok_str in [
        ("pad_id", src_tokenizer.pad_token),
        ("unk_id", src_tokenizer.unk_token),
        ("bos_id", src_tokenizer.cls_token),
        ("eos_id", src_tokenizer.sep_token),
    ]:
        orig_id = src_tokenizer.convert_tokens_to_ids(tok_str)
        if orig_id in old_to_new and hasattr(new_proto.trainer_spec, attr_name):
            setattr(new_proto.trainer_spec, attr_name, old_to_new[orig_id])
    new_proto.trainer_spec.vocab_size = len(new_proto.pieces)

    with open(os.path.join(work_dir, "spm.model"), "wb") as f:
        f.write(new_proto.SerializeToString())

    # 2) Remap tokenizer.json if present
    tok_json_path = os.path.join(work_dir, "tokenizer.json")
    if os.path.exists(tok_json_path):
        with open(tok_json_path, "r", encoding="utf-8") as f:
            tok_json = json.load(f)
        orig_vocab = tok_json["model"]["vocab"]
        n_orig = len(orig_vocab)
        tok_json["model"]["vocab"] = [orig_vocab[tid] for tid in sorted_ids if tid < n_orig]
        if "unk_id" in tok_json["model"]:
            tok_json["model"]["unk_id"] = old_to_new[src_tokenizer.unk_token_id]

        new_added = []
        for at in tok_json.get("added_tokens", []):
            if at["id"] in old_to_new:
                at_copy = dict(at)
                at_copy["id"] = old_to_new[at["id"]]
                new_added.append(at_copy)
        new_added.sort(key=lambda x: x["id"])
        tok_json["added_tokens"] = new_added
        _remap_post_processor(tok_json.get("post_processor"), old_to_new)
        with open(tok_json_path, "w", encoding="utf-8") as f:
            json.dump(tok_json, f, ensure_ascii=False)

    # 3) Remap tokenizer_config.json, special_tokens_map.json, added_tokens.json
    cfg_path = os.path.join(work_dir, "tokenizer_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            tcfg = json.load(f)
        if isinstance(tcfg.get("added_tokens_decoder"), dict):
            tcfg["added_tokens_decoder"] = {
                str(old_to_new[int(k)]): v
                for k, v in tcfg["added_tokens_decoder"].items()
                if int(k) in old_to_new
            }
        for key in ("additional_special_tokens", "extra_special_tokens"):
            if key in tcfg:
                tcfg[key] = []
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(tcfg, f, indent=2, ensure_ascii=False)

    sp_map_path = os.path.join(work_dir, "special_tokens_map.json")
    if os.path.exists(sp_map_path):
        with open(sp_map_path, "r", encoding="utf-8") as f:
            sp_map = json.load(f)
        for key in ("additional_special_tokens", "extra_special_tokens"):
            if key in sp_map:
                sp_map[key] = []
        with open(sp_map_path, "w", encoding="utf-8") as f:
            json.dump(sp_map, f, indent=2, ensure_ascii=False)

    added_json_path = os.path.join(work_dir, "added_tokens.json")
    if os.path.exists(added_json_path):
        with open(added_json_path, "r", encoding="utf-8") as f:
            added_map = json.load(f)
        added_map = {k: old_to_new[v] for k, v in added_map.items() if v in old_to_new}
        with open(added_json_path, "w", encoding="utf-8") as f:
            json.dump(added_map, f, indent=2, ensure_ascii=False)

    pruned_tok = AutoTokenizer.from_pretrained(work_dir, use_fast=os.path.exists(tok_json_path))

    core_specials = [
        src_tokenizer.pad_token,
        src_tokenizer.cls_token,
        src_tokenizer.sep_token,
        src_tokenizer.unk_token,
        src_tokenizer.mask_token,
    ]
    for sp_tok in core_specials:
        orig_id = src_tokenizer.convert_tokens_to_ids(sp_tok)
        new_id = pruned_tok.convert_tokens_to_ids(sp_tok)
        assert new_id == old_to_new[orig_id], f"Misalignment {sp_tok}: {new_id} vs {old_to_new[orig_id]}"
    assert len(pruned_tok) == len(sorted_ids), f"Tokenizer len {len(pruned_tok)} != {len(sorted_ids)}"

    # 4) Slice input embedding matrix E_pruned[j, :] = E_src[phi(j), :]
    old_emb = model.get_input_embeddings()
    new_k = len(sorted_ids)
    hidden_dim = old_emb.weight.shape[1]
    new_emb = torch.nn.Embedding(new_k, hidden_dim, padding_idx=pruned_tok.pad_token_id)
    with torch.no_grad():
        idx_tensor = torch.tensor(sorted_ids, dtype=torch.long)
        new_emb.weight.copy_(old_emb.weight[idx_tensor])
    model.set_input_embeddings(new_emb)

    model.config.vocab_size = new_k
    model.config.pad_token_id = pruned_tok.pad_token_id
    model.config.bos_token_id = pruned_tok.cls_token_id
    model.config.eos_token_id = pruned_tok.sep_token_id
    return model, pruned_tok


def main(config_path: str, data_dir: str, output_dir: str) -> None:
    os.makedirs(output_dir, exist_ok=True)
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    model_name = cfg["model"]["backbone"]
    revision = cfg["model"]["hf_revision"]
    src_tok = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=False)
    spm_proto = sp_pb2.ModelProto()
    with open(src_tok.vocab_file, "rb") as f:
        spm_proto.ParseFromString(f.read())

    splits = load_nusax_splits(cfg, data_dir=data_dir)
    st = extract_v_spec_and_candidates(splits, src_tok, spm_proto)

    configs = [
        ("Keep_All_Observed", len(st["v_spec_set"] | set(st["v_obs"])), allocate_keep_all_observed(st["v_spec_set"], set(st["v_obs"]))),
    ]
    for k in cfg["pruning"]["budgets"]:
        configs.extend([
            ("Global_Freq", k, allocate_global_freq(st["v_spec"], k, st["global_freq_ranked"], st["v_src_sorted"])),
            ("VolWeight_SinglePass", k, allocate_vol_weighted_single_pass_fair(st["v_spec"], k, st["ranked_lists"], st["per_lang_vol"], st["global_freq_ranked"], st["v_src_sorted"])),
            ("Uniform", k, allocate_uniform(st["v_spec"], k, st["ranked_lists"], st["global_freq_ranked"], st["v_src_sorted"])),
            ("FPOAP_g1.5", k, allocate_fpoap(st["v_spec"], k, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5)),
        ])

    for name, k, ids in configs:
        eta = compute_sharing_multiplier(ids, len(st["v_spec"]), st["ranked_lists"])
        out_path = os.path.join(output_dir, f"vocab_{name}_K{k}.json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"method": name, "budget_k": k, "eta_k": round(eta, 4), "token_ids": ids}, f)
        print(f"[SAVED] {name:22s} K={k:5d} | eta_K={eta:.4f} -> {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate pruned vocabulary ID sets for all methods.")
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--data_dir", default="data/nusax")
    parser.add_argument("--output_dir", default="pruned_models")
    args = parser.parse_args()
    main(args.config, args.data_dir, args.output_dir)
