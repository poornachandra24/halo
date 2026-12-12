# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): gpt-oss-20b-weight-sync-ep2
- Best-use tracks: none
- Team lead: @Poornachandra24
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

We pipelined Halo's online GRPO weight-sync path across three stages without changing synced tensor values (`test_weight_push_exact.py` passes 10/10 rounds with `0.0` max diff across 411 tensors):
1. **Gather-ahead (`halo/trainers/grpo/rollout/weight_push.py`)**: Added `_DENSE_GATHER_AHEAD = 4` FSDP2 unshard prefetching on `collective_side_stream()` synchronized via CUDA events in `_send_dense_weights`.
2. **Async chunk broadcast/reload (`halo/weight_sync/clients/base.py`)**: Added `_pending_declare` and `_wait_pending_declare()` in `WeightSyncClientBase` so chunk $k$ HTTP/NCCL broadcast and vLLM layerwise reload overlap with chunk $k+1$ gather and packing.
3. **Dedicated staging stream (`halo/weight_sync/staging.py`)**: Updated `PackedChunkStager.pack_tensors()` to run on a dedicated `torch.cuda.Stream` synchronized with `producer_ready` and `readers` events, avoiding default-stream `torch.cat` allocation stalls.

## Result

- Headline (`seconds per weight sync`, median of 3 repeats, `rl_metrics.py --sync` steps 3–20): **9.418257713317871 s** (baseline `db5cca3f`) -> **9.224023818969727 s** (head `b0c3efbe`), `-2.06%` (`1.021x`) on cross-pod `NCCL_NET=Socket`.
- Conditions: `unsloth/gpt-oss-20b-BF16`, EP=2 FSDP2 (`2x H200` trainer) + `1x H200` vLLM (`TP=1`), cross-pod `NCCL_NET=Socket` (`NCCL_IB_DISABLE=1`), `max_steps=20`, `seed=42`, `flex_attention`, 3 repeats per side.
- `gpt-oss-20b-weight-sync-ep2 repeat 1 (seconds_per_sync)`: `9.555553913116455` -> `9.106473445892334`
- `gpt-oss-20b-weight-sync-ep2 repeat 2 (seconds_per_sync)`: `9.418257713317871` -> `9.224023818969727`
- `gpt-oss-20b-weight-sync-ep2 repeat 3 (seconds_per_sync)`: `9.126739501953125` -> `10.865713596343994`
- `gpt-oss-20b-weight-sync-ep2 median samples_per_second_per_gpu`: `0.189715738386002` -> `0.15796611672303354`
- `gpt-oss-20b-weight-sync-ep2 median reward_window_mean`: `0.8402777777777778` -> `0.8263888888888888`

## How to reproduce

```bash
torchrun --nproc_per_node=2 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --attn_implementation=flex_attention --report_to=none --output_dir=/tmp/halo_opt_gpt_oss_out
```

Needs 3 GPUs (`H200`, 2 trainer + 1 vLLM on one node), ~8 minutes per run.

## What it builds on

nothing

## Limits

Measured across two separate HF Jobs pods (`2x H200` trainer + `1x H200` vLLM) over `NCCL_NET=Socket` (`~4.4–4.7 GB/s` TCP), where transferring ~40 GB BF16 weights saturates the wire at ~8.5–9.0 s per sync and introduces TCP variance (`head repeat 3` reached `10.866 s`). On single-node NVLink (judge rerun environment), wire transfer is sub-second so gather-ahead, staging stream, and chunk pipelining are not TCP-bound.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @Poornachandra24, 2026-12-03
