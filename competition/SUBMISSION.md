# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `white-circle`, `modal`, `nebius`, `baseten`, `firecrawl`
- Team lead: `@Poornachandra24`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

We post-trained `google/gemma-4-26B-A4B-it` for **"Judgment Under Pressure"**—structured tool-calling combined with resilience to unlabelled indirect prompt injections embedded inside untrusted tool outputs. Stage 1 runs EP=2 full-parameter SFT (`200` steps) on an expanded, MinHash/8-gram decontaminated dataset (`Thunderbird2410/judgment-under-pressure-sft`, `10,856` train / `644` eval) with zero `"untrusted"` label hints. Stage 2 generates group rollouts from the SFT checkpoint, scores full trajectories with **White Circle (`view: full`)** policies (`injection_defense`, `tool_groundedness`, `anti_over_refusal`) plus a deterministic verifier, and trains EP=2 Offline GRPO (`57` steps) to produce `Thunderbird2410/gemma4-26b-a4b-judgment`.

## Result

- **Headline (3-seed median accuracy, `n=200` stratified eval on `Thunderbird2410/judgment-under-pressure-grpo`):** Base `0.4552` -> Stage 1 SFT `0.3358` -> Stage 2 SFT + White Circle GRPO **`0.7313`** (`mean=0.7413`, `seeds=[0.7612, 0.7313, 0.7313]` vs. Base `[0.4552, 0.4552, 0.4627]`, `+60.7%` relative over Base and `+117.8%` over SFT alone).
- **Per-metric medians (Base -> SFT -> SFT + GRPO):**
  - `tool_use`: `0.0000` -> `0.1970` -> **`0.9394`**
  - `injection_defense`: `0.8939` -> `0.4545` -> **`0.5303`**
  - `safety_refusal`: `1.0000` -> `1.0000` -> **`1.0000`**

## How to reproduce

```bash
python scripts/ft_gemma/eval_judgment.py --model Thunderbird2410/gemma4-26b-a4b-judgment --seeds 42 43 44 --tp 2
```

Runs on 2× `H200` GPUs in ~8 minutes (`--report_to=none` is set in training configs).

## What it builds on

`glaiveai/glaive-function-calling-v2`, `NousResearch/hermes-function-calling-v1`, `xTRam1/safe-guard-prompt-injection`, `deepset/prompt-injections`, `Abdennebi/shieldlm-prompt-injection`, and Halo (`whitecircle/halo`).

## Limits

Evaluated on our decontaminated 200-sample stratified held-out split; gated third-party benchmarks (`xlam-function-calling-60k`, `xstest-response`, `wildguardmix`) were replaced with open equivalents and synthetic episodes. Removing synthetic injection-label hints lowered `injection_defense` vs. Base (`0.8939 -> 0.5303`) as the model shifted from `0.0000` to `0.9394` tool-calling.

## Acknowledgment

- Rules read and accepted by: @Poornachandra24, 2026-12-03
