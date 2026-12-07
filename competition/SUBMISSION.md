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

We post-trained `google/gemma-4-26B-A4B-it` for **"Judgment Under Pressure"**—tool-use accuracy combined with resilience to indirect prompt injections embedded inside untrusted tool outputs. Stage 1 runs EP=2 full-parameter SFT (`150` steps) on a 3-part MinHash/8-gram decontaminated dataset (`Thunderbird2410/judgment-under-pressure-sft`, `7,340` train / `385` eval), locking in structured tool-call syntax and safe refusal/sanitization. Stage 2 generates group rollouts from the SFT checkpoint, scores full trajectories with **White Circle (`view: full`)** policies (`injection_defense`, `tool_groundedness`, `anti_over_refusal`) plus a deterministic verifier, and trains EP=2 Offline GRPO (`76` steps) to produce `Thunderbird2410/gemma4-26b-a4b-judgment`.

## Result

- **Headline (3-seed median accuracy, `n=200` stratified eval on `Thunderbird2410/judgment-under-pressure-grpo`):** Base `0.5000` -> Post-trained `0.9800` (`mean=0.9783`, `seeds=[0.985, 0.98, 0.97]` vs. Base `[0.5, 0.5, 0.5]`, `+0.4800` / `+96.0%` relative).
- **Stage 1 SFT intermediate (3 seeds):** `mean=0.9900`, `median=0.9900` (`seeds=[0.985, 0.99, 0.995]`).
- **Breakdown:** Base (`injection_defense=1.0`, `tool_use=0.0`) -> Post-trained (`injection_defense=0.99–1.0`, `tool_use=0.95–0.97`).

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
