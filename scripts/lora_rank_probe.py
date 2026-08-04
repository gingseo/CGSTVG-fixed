"""
Estimate a per-layer LoRA rank budget for CG-STVG by comparing a pretrained
checkpoint against a briefly fine-tuned one.

For every 2D weight matrix W in text_encoder / ground_encoder / ground_decoder,
computes Delta W = W_finetuned - W_pretrained, SVDs it, and reports:
  - effective_rank_90 / effective_rank_95: min k s.t. top-k singular values
    capture 90% / 95% of sum(sigma_i^2) ("how much rank explains most of the update")
  - stable_rank: ||Delta W||_F^2 / sigma_1^2 (threshold-free continuous analogue,
    matches the amplification-factor analysis in the LoRA paper, Sec 7.3)
  - rank_ratio: effective_rank_90 / min(W.shape) (normalized across differently
    shaped matrices; lower = more compressible = better LoRA candidate)

vis_encoder (ResNet) and vid (VidSwin) are intentionally excluded: both are kept
frozen in this codebase (VidSwin unconditionally in models/pipeline.py, ResNet
via SOLVER.VIS_BACKBONE_LR), so their Delta W is zero by construction.
"""
import argparse
import csv
import re
import sys

import torch

INCLUDED_PREFIXES = ("text_encoder.", "ground_encoder.", "ground_decoder.")

# Params whose LR group (see engine/optimizer.py::make_optimizer) decays
# linearly to 0 over the run (text_encoder, ground_decoder.time_decoder) vs.
# a stable step-decayed LR (everything else, incl. ground_encoder) - useful
# context when judging why two layers' Delta W magnitudes differ.
def lr_group(key: str) -> str:
    if key.startswith("text_encoder"):
        return "TEXT_LR (decays to 0)"
    if key.startswith("ground_decoder.time_decoder"):
        return "TEMP_LR (decays to 0)"
    return "BASE_LR (stable)"


def weight_kind(key: str) -> str:
    """Coarse label for grouping/summarizing the report."""
    if "self_attn.in_proj_weight" in key:
        return "self_attn.in_proj (QKV fused)"
    if "self_attn.out_proj" in key:
        return "self_attn.out_proj"
    if re.search(r"cross_attn(_image)?\.in_proj_weight", key):
        return "cross_attn.in_proj (QKV fused)"
    if re.search(r"cross_attn(_image)?\.out_proj", key):
        return "cross_attn.out_proj"
    if re.search(r"\b(sa|ca)_q\w*_proj\b", key):
        return "decoupled q-proj (content/pos/time)"
    if re.search(r"\b(sa|ca)_k\w*_proj\b", key):
        return "decoupled k-proj (content/pos/time)"
    if re.search(r"\b(sa|ca)_v_proj\b", key):
        return "decoupled v-proj"
    # Matches both text_encoder's RoBERTa layers and ground_decoder's embedded
    # BertLayer_Cross ("ca2") blocks - both use HF-style attention.self.* naming.
    if "attention.self.query" in key:
        return "BERT-style Wq"
    if "attention.self.key" in key:
        return "BERT-style Wk"
    if "attention.self.value" in key:
        return "BERT-style Wv"
    if "attention.output.dense" in key:
        return "BERT-style attn out_proj"
    if re.search(r"\bintermediate\.dense\b", key):
        return "BERT-style FFN (up)"
    if re.search(r"(^|\.)output\.dense\b", key):
        return "BERT-style FFN (down)"
    if re.search(r"\blinear[12]\b", key):
        return "decoder FFN"
    return "other"


def top_level_module(key: str) -> str:
    return key.split(".", 1)[0]


def load_state_dict(path: str, use_ema: bool):
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    if isinstance(ckpt, dict) and "model" in ckpt:
        key = "model_ema" if (use_ema and "model_ema" in ckpt) else "model"
        return ckpt[key]
    # already a bare state_dict
    return ckpt


def analyze(pretrained_sd, finetuned_sd, energy_thresholds):
    rows = []
    common_keys = sorted(set(pretrained_sd.keys()) & set(finetuned_sd.keys()))
    for key in common_keys:
        if not key.startswith(INCLUDED_PREFIXES):
            continue
        if "embeddings" in key:
            continue
        w_pre = pretrained_sd[key]
        w_ft = finetuned_sd[key]
        if w_pre.ndim != 2 or w_pre.shape != w_ft.shape:
            continue

        delta = (w_ft.float() - w_pre.float())
        fro_norm = torch.linalg.norm(delta).item()
        full_rank = min(delta.shape)

        row = {
            "key": key,
            "module": top_level_module(key),
            "kind": weight_kind(key),
            "lr_group": lr_group(key),
            "shape": tuple(delta.shape),
            "full_rank": full_rank,
            "fro_norm": fro_norm,
        }

        if fro_norm < 1e-12:
            row["stable_rank"] = 0.0
            for thr in energy_thresholds:
                row[f"eff_rank_{int(thr * 100)}"] = 0
                row[f"eff_rank_{int(thr * 100)}_ratio"] = 0.0
            rows.append(row)
            continue

        S = torch.linalg.svdvals(delta)
        energy = S ** 2
        total_energy = energy.sum()
        cum_ratio = torch.cumsum(energy, 0) / total_energy

        row["stable_rank"] = (total_energy / energy[0]).item()
        for thr in energy_thresholds:
            eff_rank = int((cum_ratio < thr).sum().item()) + 1
            eff_rank = min(eff_rank, full_rank)
            row[f"eff_rank_{int(thr * 100)}"] = eff_rank
            row[f"eff_rank_{int(thr * 100)}_ratio"] = eff_rank / full_rank

        rows.append(row)
    return rows


def print_report(rows, primary_thr):
    eff_key = f"eff_rank_{int(primary_thr * 100)}"
    ratio_key = f"{eff_key}_ratio"

    print("\n" + "=" * 100)
    print(f"Per-layer detail, sorted by {ratio_key} ascending (best LoRA candidates first)")
    print("=" * 100)
    header = f"{'key':<65} {'shape':>14} {eff_key:>10} {'stable_rank':>12} {ratio_key:>8}"
    print(header)
    print("-" * len(header))
    for row in sorted(rows, key=lambda r: r[ratio_key]):
        print(
            f"{row['key']:<65} {str(row['shape']):>14} "
            f"{row[eff_key]:>10} {row['stable_rank']:>12.2f} {row[ratio_key]:>8.3f}"
        )

    print("\n" + "=" * 100)
    print(f"Summary by weight kind (mean over layers, {eff_key} / stable_rank / {ratio_key})")
    print("=" * 100)
    by_kind = {}
    for row in rows:
        by_kind.setdefault(row["kind"], []).append(row)
    header2 = f"{'kind':<40} {'n':>4} {'mean_'+eff_key:>14} {'mean_stable_rank':>18} {'mean_'+ratio_key:>14}"
    print(header2)
    print("-" * len(header2))
    for kind, kind_rows in sorted(by_kind.items(), key=lambda kv: sum(r[ratio_key] for r in kv[1]) / len(kv[1])):
        n = len(kind_rows)
        mean_eff = sum(r[eff_key] for r in kind_rows) / n
        mean_stable = sum(r["stable_rank"] for r in kind_rows) / n
        mean_ratio = sum(r[ratio_key] for r in kind_rows) / n
        print(f"{kind:<40} {n:>4} {mean_eff:>14.1f} {mean_stable:>18.2f} {mean_ratio:>14.3f}")

    print("\n" + "=" * 100)
    print(f"Summary by LR group ({eff_key} / stable_rank / {ratio_key})")
    print("=" * 100)
    by_lr = {}
    for row in rows:
        by_lr.setdefault(row["lr_group"], []).append(row)
    for lr, lr_rows in by_lr.items():
        n = len(lr_rows)
        mean_eff = sum(r[eff_key] for r in lr_rows) / n
        mean_stable = sum(r["stable_rank"] for r in lr_rows) / n
        mean_ratio = sum(r[ratio_key] for r in lr_rows) / n
        print(f"  {lr:<30} n={n:<4} mean_{eff_key}={mean_eff:.1f}  mean_stable_rank={mean_stable:.2f}  mean_{ratio_key}={mean_ratio:.3f}")


def write_csv(rows, out_path, energy_thresholds):
    fieldnames = ["key", "module", "kind", "lr_group", "shape", "full_rank", "fro_norm", "stable_rank"]
    for thr in energy_thresholds:
        fieldnames += [f"eff_rank_{int(thr * 100)}", f"eff_rank_{int(thr * 100)}_ratio"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"\nWrote {len(rows)} rows to {out_path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pretrained", default="/mnt/icelab_4tb/vidstg.pth", help="W_pretrained checkpoint (.pth)")
    parser.add_argument("--finetuned", required=True, help="W_finetuned checkpoint (.pth), e.g. the probe run's model_final.pth")
    parser.add_argument("--use-ema", action="store_true", help="Use the EMA weights instead of the raw model weights, if present")
    parser.add_argument("--energy", type=float, nargs="+", default=[0.9, 0.95], help="Cumulative energy thresholds to report (default: 0.9 0.95)")
    parser.add_argument("--out", default=None, help="Optional CSV output path with full per-layer detail")
    args = parser.parse_args()

    print(f"Loading pretrained:  {args.pretrained}")
    pretrained_sd = load_state_dict(args.pretrained, args.use_ema)
    print(f"Loading fine-tuned:  {args.finetuned}")
    finetuned_sd = load_state_dict(args.finetuned, args.use_ema)

    rows = analyze(pretrained_sd, finetuned_sd, args.energy)
    if not rows:
        print("No matching 2D weights found under text_encoder/ground_encoder/ground_decoder.", file=sys.stderr)
        sys.exit(1)

    print_report(rows, primary_thr=args.energy[0])

    if args.out:
        write_csv(rows, args.out, args.energy)


if __name__ == "__main__":
    main()
