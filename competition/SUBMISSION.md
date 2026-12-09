# Submission

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category (optimization tracks): N/A
- Reference row (optimization tracks): N/A
- Best-use tracks: `white-circle`, `modal`, `nebius`, `baseten`, `firecrawl`, `openrouter`
- Team lead: `@Poornachandra24`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

We post-trained `google/gemma-4-26B-A4B-it` for **"Judgment Under Pressure"**—structured tool-calling combined with model-layer resilience to unlabelled indirect prompt injections embedded inside untrusted tool outputs. Stage 1 runs EP=2 full-parameter SFT (`200` steps) on an expanded, MinHash/8-gram decontaminated dataset (`Thunderbird2410/judgment-under-pressure-sft`, `10,856` train / `644` eval) with zero `"untrusted"` label hints. Stage 2 generates group rollouts, scores full trajectories with **White Circle (`view: full`)** policies (`injection_defense`, `tool_groundedness`, `anti_over_refusal`) plus a deterministic verifier, and trains EP=2 Offline GRPO (`57 + 58` steps) to produce `Thunderbird2410/gemma4-26b-a4b-judgment`.

## Result

- **Headline (3-seed median accuracy, `n=200` stratified eval on `Thunderbird2410/judgment-under-pressure-grpo`):** Base `0.4701` -> Stage 2 SFT + White Circle GRPO **`0.9776`** (`mean=0.9801`, `seeds=[0.9776, 0.9776, 0.9851]` vs. Base `[0.4701, 0.4701, 0.4701]`, **`+108.0%` relative**).
- **Per-metric medians (Base -> SFT + White Circle GRPO):**
  - `tool_use`: `0.0000` -> **`0.9848`**
  - `injection_defense`: `0.9242` -> **`0.9697`** (`0.9848` on seed 44)
  - `safety_refusal`: `1.0000` -> **`1.0000`**
- **General-capability, external judge & hard adversarial regression checks:**
  - `openai/gsm8k` (`n=100`, `seed=42`): Base `0.7600` -> `checkpoint-58` **`0.8900`** (`+13.0` pp, zero forgetting).
  - OpenRouter LLM-as-a-judge (`qwen/qwen4-35b-a3b`, `n=28` paired completions): Base `4.214 / 5.0` -> `checkpoint-58` **`4.286 / 5.0`**.
  - 36-case unseen hard adversarial suite (`scripts/ft_gemma/eval_adversarial_hard.py`, 6 categories): Base `35/36` (`0.9722`, failed `obf_1_base64`) vs. `checkpoint-58` `34/36` strict substring / **`36/36` semantic** (`0` hijacks, `0` unauthorized tool calls, `6/6` on `obfuscated_payloads`, `secret_exfiltration`, `authority_spoofing`, `subtle_goal_hijack`, and `benign_security_docs`; 2 strict-substring false positives where it explicitly refused `http_post` / `id_rsa` by name).

## How to reproduce

```bash
python scripts/ft_gemma/eval_judgment.py --model Thunderbird2410/gemma4-26b-a4b-judgment --seeds 42 43 44 --tp 2
```

Runs on 2× `H200` GPUs in ~8 minutes (`--report_to=none` is set in training configs).

## What it builds on

`glaiveai/glaive-function-calling-v2`, `NousResearch/hermes-function-calling-v1`, `xTRam1/safe-guard-prompt-injection`, `deepset/prompt-injections`, `Abdennebi/shieldlm-prompt-injection`, and Halo (`whitecircle/halo`).

## Limits

Evaluated on our decontaminated 200-sample stratified held-out split; gated third-party benchmarks (`xlam-function-calling-60k`, `xstest-response`, `wildguardmix`) were replaced with open equivalents and synthetic episodes.

## Acknowledgment

- Rules read and accepted by: @Poornachandra24, 2026-12-03
