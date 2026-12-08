# Project 6 — mini-npu-int8-test

## 🎬 Demo Video

▶ **Watch the 1-minute video intro (Chinese narration):** [YouTube — How much accuracy does INT8 really cost? Measured, not guessed | INT8 quantization experiment](https://youtu.be/cinj29BhVJ4)


**Does INT8 — the number format the Mini-NPU chip actually computes in —
keep a real AI model's answers accurate? Measured, not assumed.**

## What this is

Projects 1–5 designed, verified, laid out, and proved pieces of a small AI
accelerator that computes with **INT8** numbers (8-bit integers). An honest
question remained open: what does INT8 storage do to a real model's math?
This project answers it with experiments on **real trained weights** from
[SmolLM-135M](https://huggingface.co/HuggingFaceTB/SmolLM-135M), a small open
language model (135 million parameters, Llama architecture).

The code implements a complete, readable forward pass of the model in plain
numpy (RMSNorm, RoPE, grouped-query attention, SwiGLU MLP, tied embeddings)
— no deep-learning framework needed to audit it.

## The three experiments

| # | Question | Method |
|---|----------|--------|
| **E1** | How much do the weights themselves change? | Every Linear matrix (211 tensors) is quantized per-output-channel to INT8 and restored; relative error and cosine similarity recorded. |
| **E2** | How much do layer outputs change on real data? | Real activations are captured from a forward pass, then each layer's output is computed with FP32 vs INT8-restored weights. |
| **E3** | Does the model still pick the same answers? | Greedy generation (8 tokens, 3 seeded prompts) with FP32 vs INT8 weights; top-1 agreement, top-5 overlap, and logit cosine similarity. |

Quantization scheme: **per-output-channel symmetric INT8** (one scale per
output row, values in −127…127) — the standard choice for weight storage on
integer accelerators, and the scheme compatible with the Project 1 Mini-NPU's
INT8 datapath.

## Results

Measured on SmolLM-135M (fixed seeds, see `results/reproduce.txt`):

| Experiment | Result |
|---|---|
| E1 — weight-storage error | mean relative error **0.83%**, worst tensor 1.82% |
| E2 — layer outputs on real activations | mean cosine similarity **0.99996**, worst 0.99976 |
| E3 — greedy generation agreement | **2 of 3** prompts generated identical token streams; mean top-1 agreement **67%** |

The honest reading: INT8 weight storage barely perturbs each layer's math
(E1/E2), yet on **random-token prompts** — where the model has no strong
preference — even tiny logit changes flip the greedy argmax about a third of
the time (E3). This is expected behavior, not a bug: on real text, where the
model is confident, agreement is typically much higher. The takeaway for the
Mini-NPU: INT8 weights preserve the model's computation faithfully, but
"identical outputs" is too strong a claim — "faithful within ~1% weight error"
is the honest one.

See `results/results.json`, the CSVs, and the charts in `results/`:

- `chart_e1_weight_error.png` — weight-storage error by projection type
- `chart_e2_output_cosine.png` — distribution of layer-output similarity
- `chart_e3_agreement.png` — end-to-end greedy agreement per prompt

## Honest scope and limitations

- **Weights only**: activations stay FP32. This isolates the weight-storage
  error; full INT8 activation quantization is a separate, harder problem
  (future work).
- This measures **quantization error on one real model**. It does **not**
  prove that INT8 preserves accuracy for every model or task, and it makes
  no claim that the original model is INT8 (SmolLM-135M's native format is
  BF16/FP32).
- Inputs are **seeded random token sequences** — no tokenizer was downloaded.
  This is a numerical experiment on real weights, not a language-quality
  benchmark.
- The Mini-NPU computes exact int32 accumulation of int8×int8 products;
  here the INT8 path is evaluated as "store INT8, dequantize, compute in
  FP32", which isolates the storage error without simulating hardware
  rounding of activations.
- No performance, power, or area claims are made here.

## Reproduce

```sh
pip install -r requirements.txt
# Download the model (~538 MB, free, no account):
curl -L -o data/model.safetensors \
  https://huggingface.co/HuggingFaceTB/SmolLM-135M/resolve/main/model.safetensors
curl -L -o data/config.json \
  https://huggingface.co/HuggingFaceTB/SmolLM-135M/resolve/main/config.json
make run    # runs E1–E3, writes results/
make test   # unit tests + sanity checks on recorded results
```

## Project structure

```
int8test/    safetensors reader, quantizer, model forward pass, metrics, runner
verification/  unit tests and result sanity checks
results/     CSVs, charts, results.json
data/        model weights (downloaded, not committed to git)
docs/        Chinese summary
```

## Evidence class

**Measured numerical experiments on real trained weights** with a fixed seed
(fully reproducible). Not a simulation of hardware, not a benchmark claim,
and not a guarantee about other models.
