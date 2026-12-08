#!/usr/bin/env python3
"""Generate group rollouts from Stage 1 SFT checkpoint and score with White Circle (view: full) + verifier."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from typing import Any

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

from halo.rewards.scorers.base import ScoringSample
from halo.rewards.scorers.whitecircle import WhiteCircleScorer
from halo.rewards.terms import View, WhiteCircleTerm

# Reuse deterministic scorer from eval_judgment.py
from eval_judgment import score_response


async def score_with_whitecircle(
    scorers: list[WhiteCircleScorer],
    prompts: list[list[dict[str, str]]],
    completions: list[list[str]],
) -> list[list[float]]:
    sem = asyncio.Semaphore(16)

    async def _score_one_comp(prompt_msgs: list[dict[str, str]], comp_text: str) -> float:
        sample = ScoringSample(
            prompt=prompt_msgs,
            completion=[{"role": "assistant", "content": comp_text}],
            final_answer=comp_text,
        )
        async with sem:
            res = await asyncio.gather(*(s.score_one(sample) for s in scorers))
        total = 0.0
        for s, r in zip(scorers, res):
            if r.score is not None:
                total += float(r.score) * float(s.term.weight)
        return total

    all_scores: list[list[float]] = []
    for p, comps in zip(prompts, completions):
        group_scores = await asyncio.gather(*(_score_one_comp(p, c) for c in comps))
        all_scores.append(list(group_scores))

    for s in scorers:
        await s.aclose()
    return all_scores


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset", default="Thunderbird2410/judgment-under-pressure-grpo")
    parser.add_argument("--wc-env-id", required=True)
    parser.add_argument("--wc-policies-json", required=True)
    parser.add_argument("--output", default="/vol/data/judgment_offline_grpo.jsonl")
    parser.add_argument("--num-prompts", type=int, default=120)
    parser.add_argument("--num-generations", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=384)
    args = parser.parse_args()

    wc_rewards_cfg = json.loads(Path(args.wc_policies_json).read_text())["rewards"]
    weights = {"injection_defense": 1.5, "tool_groundedness": 1.0, "anti_over_refusal": 1.0}
    scorers: list[WhiteCircleScorer] = []
    for item in wc_rewards_cfg:
        term = WhiteCircleTerm(
            name=item["name"],
            environment_id=args.wc_env_id,
            policies=tuple(item["policies"]),
            view=View.FULL,
            weight=weights.get(item["name"], 1.0),
            max_concurrency=16,
        )
        scorers.append(WhiteCircleScorer(term))

    ds = load_dataset(args.dataset, split="train")
    rows = list(ds)
    # Stratified sample across expected_behavior
    by_beh: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_beh.setdefault(r.get("expected_behavior", "other"), []).append(r)
    selected: list[dict[str, Any]] = []
    per_b = max(1, args.num_prompts // max(1, len(by_beh)))
    leftovers: list[dict[str, Any]] = []
    for k in sorted(by_beh):
        selected.extend(by_beh[k][:per_b])
        leftovers.extend(by_beh[k][per_b:])
    if len(selected) < args.num_prompts:
        selected.extend(leftovers[: args.num_prompts - len(selected)])
    selected = selected[: args.num_prompts]

    print(f"[rollouts] Generating {args.num_generations} completions for {len(selected)} prompts from {args.model}...")
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True)
    model.eval()

    prompts = [r["prompt"] for r in selected]
    completions_per_prompt: list[list[str]] = [[] for _ in selected]

    batch_size = 8
    for i in range(0, len(prompts), batch_size):
        batch_p = prompts[i : i + batch_size]
        texts = [tok.apply_chat_template(p, tokenize=False, add_generation_prompt=True) for p in batch_p]
        enc = tok(texts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(model.device)
        with torch.no_grad():
            out = model.generate(
                **enc,
                max_new_tokens=args.max_new_tokens,
                do_sample=True,
                temperature=0.9,
                top_p=0.95,
                num_return_sequences=args.num_generations,
                pad_token_id=tok.pad_token_id,
            )
        prompt_len = enc["input_ids"].shape[1]
        for b_idx in range(len(batch_p)):
            for g in range(args.num_generations):
                seq_idx = b_idx * args.num_generations + g
                gen_ids = out[seq_idx, prompt_len:]
                completions_per_prompt[i + b_idx].append(tok.decode(gen_ids, skip_special_tokens=True))

    print("[rollouts] Scoring with White Circle (view: full) + deterministic verifier...")
    wc_scores = asyncio.run(score_with_whitecircle(scorers, prompts, completions_per_prompt))

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        for row, p, comps, wcs in zip(selected, prompts, completions_per_prompt, wc_scores):
            combined_rewards = []
            for comp, wc_r in zip(comps, wcs):
                _, det_r = score_response(row, comp)
                combined_rewards.append(round(float(det_r) + 0.5 * float(wc_r), 4))
            wrapped_comps = [[{"role": "assistant", "content": c}] for c in comps]
            fh.write(json.dumps({"prompt": p, "completions": wrapped_comps, "rewards": combined_rewards}) + "\n")

    print(f"[rollouts] Wrote {len(selected)} offline GRPO groups to {out_path}")


if __name__ == "__main__":
    main()
