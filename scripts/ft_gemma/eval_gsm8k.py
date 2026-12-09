#!/usr/bin/env python3
"""General-capability regression check on openai/gsm8k (Base vs. Post-Trained)."""

from __future__ import annotations

import argparse
import re
import statistics

from datasets import load_dataset

from eval_judgment import generate_all_seeds


def extract_number(text: str) -> str:
    m = re.search(r"####\s*([-+]?\d[\d,]*\.?\d*)", text)
    if m:
        return m.group(1).replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*\.?\d*", text)
    return nums[-1].replace(",", "") if nums else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tp", type=int, default=2)
    args = parser.parse_args()

    ds = load_dataset("openai/gsm8k", "main", split="test")
    if args.max_samples and len(ds) > args.max_samples:
        ds = ds.select(range(args.max_samples))
    rows = list(ds)
    prompts = [
        [{"role": "user", "content": f"Solve this math problem step by step and end with '#### <number>'.\n\n{r['question']}"}]
        for r in rows
    ]
    comps = generate_all_seeds(args.model, prompts, seeds=[args.seed], max_tokens=384, tp=args.tp)[args.seed]
    correct = []
    for r, c in zip(rows, comps):
        gt = extract_number(r["answer"])
        pred = extract_number(c)
        correct.append(1.0 if (gt and pred == gt) else 0.0)
    acc = statistics.mean(correct)
    print(f"GSM8K model={args.model} n={len(rows)} seed={args.seed} accuracy={acc:.4f}")


if __name__ == "__main__":
    main()
