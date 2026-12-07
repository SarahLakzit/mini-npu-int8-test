"""Runs the three INT8 experiments and writes results/ artifacts.

E1: weight-storage error for every Linear matrix (per-channel INT8 vs FP32).
E2: Linear-layer output error on real activations captured from a forward pass.
E3: end-to-end greedy-generation agreement between the FP32 model and the
    same model with all Linear weights stored as INT8.

Inputs are seeded random token id sequences — no tokenizer is downloaded;
this is a numerical experiment on real trained weights, not a language
quality benchmark.
"""

import csv
import json
from pathlib import Path

import numpy as np

from .metrics import (cosine_similarity, max_abs_error,
                      relative_frobenius_error, topk_overlap)
from .model import SmolLM
from .quantize import quantize_per_channel, dequantize
from .safetensors_io import SafetensorsFile

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"

PROJ_NAMES = ("q_proj", "k_proj", "v_proj", "o_proj",
              "gate_proj", "up_proj", "down_proj")


def load_models(quantize_second=True):
    config = json.loads((DATA / "config.json").read_text())
    store = SafetensorsFile(DATA / "model.safetensors")
    fp32 = SmolLM(store, config, quantize=False)
    int8 = SmolLM(store, config, quantize=True) if quantize_second else None
    return store, config, fp32, int8


def experiment_e1(store, fp32):
    """Weight-storage error for every Linear matrix."""
    rows = []
    names = [n for n in store.names() if n.endswith("proj.weight")]
    names.append("model.embed_tokens.weight")
    for name in sorted(names):
        w = np.asarray(store.load(name), dtype=np.float32)
        q, scale = quantize_per_channel(w)
        w_rt = dequantize(q, scale)
        rows.append({
            "tensor": name,
            "out_features": w.shape[0],
            "in_features": w.shape[1],
            "rel_frobenius_error": relative_frobenius_error(w, w_rt),
            "cosine_similarity": cosine_similarity(w, w_rt),
            "max_abs_error": max_abs_error(w, w_rt),
        })
    _write_csv(RESULTS / "e1_weight_errors.csv", rows)
    return rows


def experiment_e2(store, fp32, seed=1234, seq_len=16):
    """Linear-layer output error on real captured activations."""
    rng = np.random.default_rng(seed)
    tokens = rng.integers(0, fp32.config["vocab_size"], size=seq_len)
    _, captured = fp32.hidden_states(tokens, capture_linear_inputs=True)

    rows = []
    for i in range(fp32.n_layers):
        prefix = f"model.layers.{i}."
        for proj in PROJ_NAMES:
            w = np.asarray(store.load(prefix + {
                "q_proj": "self_attn.q_proj.weight",
                "k_proj": "self_attn.k_proj.weight",
                "v_proj": "self_attn.v_proj.weight",
                "o_proj": "self_attn.o_proj.weight",
                "gate_proj": "mlp.gate_proj.weight",
                "up_proj": "mlp.up_proj.weight",
                "down_proj": "mlp.down_proj.weight",
            }[proj]), dtype=np.float32)
            key = {
                "q_proj": f"layers.{i}.q_proj.input",
                "k_proj": f"layers.{i}.k_proj.input",
                "v_proj": f"layers.{i}.v_proj.input",
                "o_proj": f"layers.{i}.o_proj.input",
                "gate_proj": f"layers.{i}.gate_proj.input",
                "up_proj": f"layers.{i}.up_proj.input",
                "down_proj": f"layers.{i}.down_proj.input",
            }[proj]
            x = captured[key]
            y_fp32 = x @ w.T
            q, scale = quantize_per_channel(w)
            y_int8 = x @ dequantize(q, scale).T
            rows.append({
                "layer": i,
                "projection": proj,
                "rel_output_error": relative_frobenius_error(y_fp32, y_int8),
                "cosine_similarity": cosine_similarity(y_fp32, y_int8),
                "max_abs_error": max_abs_error(y_fp32, y_int8),
            })
    _write_csv(RESULTS / "e2_activation_errors.csv", rows)
    return rows


def experiment_e3(fp32, int8, n_prompts=3, prompt_len=8, gen_steps=8, seed=7):
    """Greedy-generation agreement between FP32 and INT8-weights models."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_prompts):
        prompt = rng.integers(0, fp32.config["vocab_size"], size=prompt_len).tolist()
        out_fp32 = fp32.greedy_generate(prompt, gen_steps)
        out_int8 = int8.greedy_generate(prompt, gen_steps)
        gen_fp32 = out_fp32[prompt_len:]
        gen_int8 = out_int8[prompt_len:]
        agree = sum(1 for a, b in zip(gen_fp32, gen_int8) if a == b) / gen_steps
        # logit-level comparison at the final position of each trajectory
        logits_fp32 = fp32.logits(out_fp32)[-1]
        logits_int8 = int8.logits(out_fp32)[-1]  # same context for fairness
        rows.append({
            "prompt": p,
            "top1_agreement": agree,
            "identical_generations": gen_fp32 == gen_int8,
            "top5_overlap_final": topk_overlap(logits_fp32, logits_int8, k=5),
            "logit_cosine_final": cosine_similarity(logits_fp32, logits_int8),
        })
    _write_csv(RESULTS / "e3_agreement.csv", rows)
    return rows


def make_charts(e1_rows, e2_rows, e3_rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Chart 1: relative weight error by projection type
    proj_err = {}
    for row in e1_rows:
        if "layers" in row["tensor"]:
            proj = row["tensor"].rsplit(".", 2)[-2]
        else:
            proj = "embed/lm_head"
        proj_err.setdefault(proj, []).append(row["rel_frobenius_error"])
    labels = sorted(proj_err)
    means = [float(np.mean(proj_err[k])) for k in labels]
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(labels, means, color="#3b6ea5")
    ax.set_ylabel("mean relative Frobenius error")
    ax.set_title("E1 — INT8 weight-storage error by projection type (SmolLM-135M)")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_e1_weight_error.png", dpi=150)
    plt.close(fig)

    # Chart 2: distribution of per-Linear output cosine similarity
    cos = [row["cosine_similarity"] for row in e2_rows]
    fig, ax = plt.subplots(figsize=(8, 4))
    lo = min(cos)
    ax.hist(cos, bins=40, range=(lo - 1e-6, 1.0), color="#4c9a2a")
    ax.set_xlabel("cosine similarity (FP32 vs INT8-weights output)")
    ax.set_ylabel("count")
    ax.set_title("E2 — Linear-layer output similarity on real activations")
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_e2_output_cosine.png", dpi=150)
    plt.close(fig)

    # Chart 3: end-to-end agreement per prompt
    fig, ax = plt.subplots(figsize=(6, 4))
    xs = [f"prompt {r['prompt']}" for r in e3_rows]
    ax.bar(xs, [r["top1_agreement"] for r in e3_rows], color="#b0526b")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("greedy top-1 agreement (8 generated tokens)")
    ax.set_title("E3 — FP32 vs INT8-weights greedy generation agreement")
    fig.tight_layout()
    fig.savefig(RESULTS / "chart_e3_agreement.png", dpi=150)
    plt.close(fig)


def _write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    RESULTS.mkdir(exist_ok=True)
    print("loading models (FP32 and INT8-weights) ...")
    store, config, fp32, int8 = load_models()

    print("E1: weight-storage error ...")
    e1 = experiment_e1(store, fp32)
    mean_e1 = float(np.mean([r["rel_frobenius_error"] for r in e1]))
    print(f"    mean relative weight error: {mean_e1:.6f}")

    print("E2: layer-output error on real activations ...")
    e2 = experiment_e2(store, fp32)
    mean_cos = float(np.mean([r["cosine_similarity"] for r in e2]))
    print(f"    mean output cosine similarity: {mean_cos:.6f}")

    print("E3: greedy-generation agreement ...")
    e3 = experiment_e3(fp32, int8)
    mean_agree = float(np.mean([r["top1_agreement"] for r in e3]))
    print(f"    mean top-1 agreement: {mean_agree:.3f}")

    print("charts ...")
    make_charts(e1, e2, e3)

    summary = {
        "model": "HuggingFaceTB/SmolLM-135M",
        "model_file_sha256_note": "see results/reproduce.txt for download URL",
        "quantization": "per-output-channel symmetric INT8, weights only, "
                        "activations FP32",
        "e1_mean_rel_weight_error": mean_e1,
        "e1_max_rel_weight_error": max(r["rel_frobenius_error"] for r in e1),
        "e2_mean_output_cosine": mean_cos,
        "e2_min_output_cosine": min(r["cosine_similarity"] for r in e2),
        "e3_mean_top1_agreement": mean_agree,
        "e3_identical_generations": sum(1 for r in e3 if r["identical_generations"]),
        "e3_prompts": len(e3),
    }
    (RESULTS / "results.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
