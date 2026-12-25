"""Phase 2: Native PyTorch FP32 fine-tuning across 5 seeds with shard execution (A-D),
atomic epoch checkpointing, auto-resume, and per-language post-pruning audits."""
import argparse
import gc
import os
import shutil
import time

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import numpy as np
import pandas as pd
import torch
import yaml
from sentencepiece import sentencepiece_model_pb2 as sp_pb2
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, get_linear_schedule_with_warmup, set_seed

from src.compute_fertility import compute_fertility, extract_v_spec_and_candidates, load_nusax_splits
from src.prune_vocab import (
    allocate_fpoap,
    allocate_global_freq,
    allocate_keep_all_observed,
    allocate_single_pass_fertility_fair,
    allocate_uniform,
    allocate_vol_weighted_single_pass_fair,
    build_pruned_model_and_tokenizer,
    compute_sharing_multiplier,
)


class NusaXTorchDataset(Dataset):
    def __init__(self, texts, labels, tok, max_len=96):
        enc = tok(list(texts), truncation=True, max_length=max_len, padding=False)
        self.input_ids = enc["input_ids"]
        self.attention_mask = enc["attention_mask"]
        self.labels = list(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return {
            "input_ids": self.input_ids[idx],
            "attention_mask": self.attention_mask[idx],
            "labels": self.labels[idx],
        }


def make_collate_fn(pad_id: int):
    def collate(batch):
        max_l = max(len(x["input_ids"]) for x in batch)
        input_ids = [x["input_ids"] + [pad_id] * (max_l - len(x["input_ids"])) for x in batch]
        attn_mask = [x["attention_mask"] + [0] * (max_l - len(x["attention_mask"])) for x in batch]
        labels = [x["labels"] for x in batch]
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    return collate


@torch.no_grad()
def predict_loader(model, loader, device):
    model.eval()
    all_preds, all_labels = [], []
    for batch in loader:
        logits = model(
            input_ids=batch["input_ids"].to(device),
            attention_mask=batch["attention_mask"].to(device),
        ).logits
        all_preds.extend(torch.argmax(logits, dim=-1).cpu().numpy().tolist())
        all_labels.extend(batch["labels"].numpy().tolist())
    return np.array(all_preds), np.array(all_labels)


@torch.no_grad()
def profile_inference_vram_latency(model, tok, sample_text, device, n_warmup=10, n_bench=100, max_len=96):
    model.eval()
    enc = tok([sample_text], truncation=True, max_length=max_len, padding="max_length", return_tensors="pt")
    inp = {k: v.to(device) for k, v in enc.items() if k in ("input_ids", "attention_mask")}
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    for _ in range(n_warmup):
        _ = model(**inp)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_bench):
        _ = model(**inp)
    torch.cuda.synchronize()
    t1 = time.perf_counter()
    inf_lat_ms = (t1 - t0) / n_bench * 1000.0
    inf_vram_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return round(inf_vram_mb, 2), round(inf_lat_ms, 3)


def audit_post_pruning_test(tok, test_dict, target_langs, method_name, budget_k):
    rows = []
    unk_id = tok.unk_token_id
    for lang in target_langs:
        texts = test_dict[lang]["text"].tolist()
        f_post = compute_fertility(texts, tok)
        tot_tok, unk_tok = 0, 0
        for s in texts:
            ids = tok.encode(str(s), add_special_tokens=False)
            tot_tok += len(ids)
            unk_tok += sum(1 for x in ids if x == unk_id)
        rows.append(
            {
                "Budget_K": budget_k,
                "Method": method_name,
                "ISO": lang,
                "Post_Fertility": round(f_post, 4),
                "Post_UNK_Pct": round(unk_tok / max(tot_tok, 1) * 100.0, 4),
            }
        )
    df_p = pd.DataFrame(rows)
    return df_p, float(df_p["Post_Fertility"].mean()), float(df_p["Post_UNK_Pct"].mean())


def save_checkpoint_atomic(state_dict_obj, ckpt_path):
    tmp_path = ckpt_path + ".tmp"
    torch.save(state_dict_obj, tmp_path)
    os.replace(tmp_path, ckpt_path)


def run_finetune_fp32(model, tok, train_df, valid_df, test_dict, target_langs, cfg, seed, pred_save_path, ckpt_path, device, enable_ckpt=True):
    set_seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    tcfg = cfg["training"]
    ecfg = cfg["evaluation"]
    max_len = tcfg["max_seq_length"]
    epochs = tcfg["epochs"]

    model.to(device)
    collate_fn = make_collate_fn(tok.pad_token_id)

    tr_ds = NusaXTorchDataset(train_df["text"], train_df["label_id"], tok, max_len=max_len)
    va_ds = NusaXTorchDataset(valid_df["text"], valid_df["label_id"], tok, max_len=max_len)
    tr_loader = DataLoader(tr_ds, batch_size=tcfg["train_batch_size"], shuffle=True, collate_fn=collate_fn)
    va_loader = DataLoader(va_ds, batch_size=tcfg["eval_batch_size"], shuffle=False, collate_fn=collate_fn)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(tcfg["learning_rate"]),
        eps=float(tcfg["adam_epsilon"]),
        weight_decay=float(tcfg["weight_decay"]),
    )
    total_steps = len(tr_loader) * epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(tcfg["warmup_ratio"] * total_steps), total_steps)

    start_epoch = 0
    best_val_f1 = -1.0
    best_state = None
    elapsed_prev_sec = 0.0
    peak_vram_prev_mb = 0.0

    if enable_ckpt and os.path.exists(ckpt_path):
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state"])
        model.to(device)
        optimizer.load_state_dict(ckpt["optimizer_state"])
        for state in optimizer.state.values():
            for k, v in state.items():
                if isinstance(v, torch.Tensor):
                    state[k] = v.to(device)
        scheduler.load_state_dict(ckpt["scheduler_state"])
        start_epoch = ckpt["next_epoch"]
        best_val_f1 = ckpt["best_val_f1"]
        best_state = ckpt["best_state"]
        elapsed_prev_sec = ckpt["elapsed_sec"]
        peak_vram_prev_mb = ckpt["peak_vram_mb"]
        torch.set_rng_state(ckpt["torch_rng"])
        if torch.cuda.is_available() and ckpt.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(ckpt["cuda_rng"], device)
        np.random.set_state(ckpt["numpy_rng"])
        del ckpt
        gc.collect()

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    t_session_start = time.time()

    for epoch in range(start_epoch, epochs):
        model.train()
        for batch in tr_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
            )
            out.loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(tcfg["max_grad_norm"]))
            optimizer.step()
            scheduler.step()

        va_preds, va_labels = predict_loader(model, va_loader, device)
        val_f1 = f1_score(va_labels, va_preds, average="macro") * 100.0
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        cur_peak_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
        peak_vram_prev_mb = max(peak_vram_prev_mb, cur_peak_mb)
        total_elapsed_sec = elapsed_prev_sec + (time.time() - t_session_start)
        print(f"    Epoch {epoch + 1}/{epochs} | Val Macro-F1: {val_f1:.2f}% (Best: {best_val_f1:.2f}%)")

        if enable_ckpt and epoch < epochs - 1:
            save_checkpoint_atomic(
                {
                    "next_epoch": epoch + 1,
                    "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "best_val_f1": best_val_f1,
                    "best_state": best_state,
                    "elapsed_sec": total_elapsed_sec,
                    "peak_vram_mb": peak_vram_prev_mb,
                    "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state(device) if torch.cuda.is_available() else None,
                    "numpy_rng": np.random.get_state(),
                },
                ckpt_path,
            )

    peak_train_vram_mb = round(peak_vram_prev_mb, 2)
    train_min = round((elapsed_prev_sec + (time.time() - t_session_start)) / 60.0, 2)

    model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
    per_lang_f1 = {}
    all_test_preds = []
    for lang in target_langs:
        df_t = test_dict[lang]
        te_ds = NusaXTorchDataset(df_t["text"], df_t["label_id"], tok, max_len=max_len)
        te_loader = DataLoader(te_ds, batch_size=tcfg["eval_batch_size"], shuffle=False, collate_fn=collate_fn)
        preds, labels = predict_loader(model, te_loader, device)
        per_lang_f1[lang] = round(f1_score(labels, preds, average="macro") * 100.0, 4)
        all_test_preds.append(preds)

    tmp_pred = pred_save_path + ".tmp.npy"
    np.save(tmp_pred, np.concatenate(all_test_preds))
    os.replace(tmp_pred, pred_save_path)

    del best_state, optimizer, scheduler
    inf_vram_mb, inf_lat_ms = profile_inference_vram_latency(
        model,
        tok,
        test_dict["bug"]["text"].iloc[0],
        device,
        n_warmup=ecfg["latency_warmup_passes"],
        n_bench=ecfg["latency_timed_passes"],
        max_len=max_len,
    )

    scores = list(per_lang_f1.values())
    return {
        "Val_MacroF1": round(best_val_f1, 4),
        "Test_MacroF1": round(float(np.mean(scores)), 4),
        "Seed_Fairness_Gap": round(float(max(scores) - min(scores)), 4),
        "Peak_Train_VRAM_MB": peak_train_vram_mb,
        "Peak_Inf_VRAM_MB": inf_vram_mb,
        "Inf_Latency_ms": inf_lat_ms,
        "Train_Min": train_min,
        **{f"F1_{l}": per_lang_f1[l] for l in target_langs},
    }


def main(config_path: str, data_dir: str, shard: str, output_dir: str, tmp_dir: str) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    assert device.type == "cuda", "CUDA GPU (e.g., NVIDIA L4) is required for training."

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    preds_dir = os.path.join(output_dir, "predictions")
    ckpt_dir = os.path.join(output_dir, "active_ckpts")
    os.makedirs(preds_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs(tmp_dir, exist_ok=True)

    raw_csv = os.path.join(output_dir, f"results_5seeds_Shard_{shard}.csv")
    post_fert_csv = os.path.join(output_dir, f"appendix_post_fertility_Shard_{shard}.csv")

    model_name = cfg["model"]["backbone"]
    revision = cfg["model"]["hf_revision"]
    target_langs = list(cfg["dataset"]["iso_to_folder"].keys())
    seeds = cfg["training"]["seeds"]

    splits = load_nusax_splits(cfg, data_dir=data_dir)
    train_df = pd.concat([splits["train"][l][["text", "label_id", "lang"]] for l in target_langs], ignore_index=True)
    valid_df = pd.concat([splits["valid"][l][["text", "label_id", "lang"]] for l in target_langs], ignore_index=True)
    test_dict = {l: splits["test"][l][["text", "label_id", "lang"]].reset_index(drop=True) for l in target_langs}

    src_tok = AutoTokenizer.from_pretrained(model_name, revision=revision, use_fast=False)
    spm_proto = sp_pb2.ModelProto()
    with open(src_tok.vocab_file, "rb") as f:
        spm_proto.ParseFromString(f.read())

    st = extract_v_spec_and_candidates(splits, src_tok, spm_proto)
    k_keep_all = len(st["v_spec_set"] | set(st["v_obs"]))

    shard_configs = {
        "A": [
            ("Full_Unpruned", 250101, None, True),
            ("Keep_All_Observed", k_keep_all, allocate_keep_all_observed(st["v_spec_set"], set(st["v_obs"])), False),
            ("Global_Freq", 2000, allocate_global_freq(st["v_spec"], 2000, st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("VolWeight_SinglePass", 2000, allocate_vol_weighted_single_pass_fair(st["v_spec"], 2000, st["ranked_lists"], st["per_lang_vol"], st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("Uniform", 2000, allocate_uniform(st["v_spec"], 2000, st["ranked_lists"], st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("FPOAP_g1.5", 2000, allocate_fpoap(st["v_spec"], 2000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5), False),
        ],
        "B": [
            ("Global_Freq", 5000, allocate_global_freq(st["v_spec"], 5000, st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("VolWeight_SinglePass", 5000, allocate_vol_weighted_single_pass_fair(st["v_spec"], 5000, st["ranked_lists"], st["per_lang_vol"], st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("Uniform", 5000, allocate_uniform(st["v_spec"], 5000, st["ranked_lists"], st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("FPOAP_g1.5", 5000, allocate_fpoap(st["v_spec"], 5000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5), False),
        ],
        "C": [
            ("Global_Freq", 8000, allocate_global_freq(st["v_spec"], 8000, st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("VolWeight_SinglePass", 8000, allocate_vol_weighted_single_pass_fair(st["v_spec"], 8000, st["ranked_lists"], st["per_lang_vol"], st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("Uniform", 8000, allocate_uniform(st["v_spec"], 8000, st["ranked_lists"], st["global_freq_ranked"], st["v_src_sorted"]), False),
            ("FPOAP_g1.5", 8000, allocate_fpoap(st["v_spec"], 8000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5), False),
        ],
        "D": [
            ("Abl_FPOAP_g1.0", 5000, allocate_fpoap(st["v_spec"], 5000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.0), False),
            ("Abl_FPOAP_g2.0", 5000, allocate_fpoap(st["v_spec"], 5000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=2.0), False),
            ("Abl_Order_Asc", 5000, allocate_fpoap(st["v_spec"], 5000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5, order="ascending"), False),
            ("Abl_Order_Rand", 5000, allocate_fpoap(st["v_spec"], 5000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5, order="random", order_seed=42), False),
            ("Abl_SinglePass_Fair", 5000, allocate_single_pass_fertility_fair(st["v_spec"], 5000, st["ranked_lists"], st["fertilities"], st["global_freq_ranked"], st["v_src_sorted"], gamma=1.5), False),
        ],
    }

    completed_keys = set()
    if os.path.exists(raw_csv):
        df_prev = pd.read_csv(raw_csv)
        completed_keys = set(zip(df_prev["Method"], df_prev["Budget_K"], df_prev["Seed"]))

    post_fert_logged = set()
    if os.path.exists(post_fert_csv):
        df_pf_prev = pd.read_csv(post_fert_csv)
        post_fert_logged = set(zip(df_pf_prev["Method"], df_pf_prev["Budget_K"]))

    for method_name, budget_k, sel_ids, is_full in shard_configs[shard]:
        eta_val = None if is_full else round(compute_sharing_multiplier(sel_ids, len(st["v_spec"]), st["ranked_lists"]), 4)
        emb_params_m = round((251000 if is_full else budget_k) * 768 / 1e6, 2)

        for seed in seeds:
            key = (method_name, budget_k, seed)
            run_id = f"{method_name}_K{budget_k}_s{seed}"
            pred_path = os.path.join(preds_dir, f"preds_{run_id}.npy")
            ckpt_path = os.path.join(ckpt_dir, f"{run_id}_resume.pt")

            if key in completed_keys and os.path.exists(pred_path):
                print(f"[SKIP] {key}")
                continue

            print(f"\n[RUN] {run_id}")
            work_dir = os.path.join(tmp_dir, run_id)
            model, tok = build_pruned_model_and_tokenizer(
                model_name, revision, src_tok, spm_proto, sel_ids, work_dir, num_labels=3, is_full=is_full
            )
            total_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

            df_pf, mean_post_fert, mean_post_unk = audit_post_pruning_test(tok, test_dict, target_langs, method_name, budget_k)
            if (method_name, budget_k) not in post_fert_logged:
                df_pf.to_csv(post_fert_csv, mode="a", header=not os.path.exists(post_fert_csv), index=False)
                post_fert_logged.add((method_name, budget_k))

            res = run_finetune_fp32(
                model, tok, train_df, valid_df, test_dict, target_langs, cfg, seed, pred_path, ckpt_path, device
            )
            row = {
                "Shard": shard,
                "Budget_K": budget_k,
                "Method": method_name,
                "Seed": seed,
                "Emb_Params_M": emb_params_m,
                "Total_Params_M": total_params_m,
                "Eta_K": "n/a" if eta_val is None else eta_val,
                "Mean_Post_Fertility": round(mean_post_fert, 4),
                "Mean_Post_UNK_Pct": round(mean_post_unk, 4),
                **res,
            }
            pd.DataFrame([row]).to_csv(raw_csv, mode="a", header=not os.path.exists(raw_csv), index=False)
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)

            del model, tok
            gc.collect()
            torch.cuda.empty_cache()
            shutil.rmtree(work_dir, ignore_errors=True)

    print(f"Completed Shard {shard}.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run 5-seed FP32 fine-tuning shard.")
    parser.add_argument("--config", default="configs/experiment_config.yaml")
    parser.add_argument("--data_dir", default="data/nusax")
    parser.add_argument("--shard", required=True, choices=["A", "B", "C", "D"])
    parser.add_argument("--output_dir", default="results")
    parser.add_argument("--tmp_dir", default="/tmp/fpoap_spm_tmp")
    args = parser.parse_args()
    main(args.config, args.data_dir, args.shard, args.output_dir, args.tmp_dir)
