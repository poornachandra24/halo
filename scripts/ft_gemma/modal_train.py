#!/usr/bin/env python3
"""Modal GPU runner for Track 2 (ft-gemma): SFT, Online GRPO (White Circle), and 3-seed Eval."""

from __future__ import annotations

import os
from pathlib import Path
import modal

app = modal.App("halo-ft-gemma-train")

vol = modal.Volume.from_name("halo-ft-gemma-vol", create_if_missing=True)

REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path("/workspace")

image = modal.Image.from_registry("public.ecr.aws/whitecircle/halo:hopper-1.3.0rc2", add_python="3.11").run_commands(
    "/usr/bin/python -m pip install --no-cache-dir 'whitecircle>=0.1.0,<0.2.0'"
)
if modal.is_local():
    image = (
        image.add_local_dir(str(REPO_ROOT / "examples/ft_gemma"), remote_path="/workspace/examples/ft_gemma")
        .add_local_dir(str(REPO_ROOT / "examples/grpo/online/whitecircle"), remote_path="/workspace/examples/grpo/online/whitecircle")
        .add_local_dir(str(REPO_ROOT / "scripts/ft_gemma"), remote_path="/workspace/scripts/ft_gemma")
    )


def _load_secrets() -> dict[str, str]:
    if not modal.is_local():
        return {}
    env_path = REPO_ROOT.parent / ".env"
    secrets: dict[str, str] = {}
    if env_path.is_file():
        for line in env_path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            if k in {"WHITECIRCLE_API_KEY", "OPENROUTER_API_KEY"}:
                secrets[k] = v
    hf_token = os.getenv("HF_TOKEN") or (Path.home() / ".cache/huggingface/token").read_text().strip()
    secrets["HF_TOKEN"] = hf_token
    return secrets


def _run(cmd: list[str], cwd: str = "/workspace") -> str:
    import subprocess

    print("RUN:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, cwd=cwd, text=True, capture_output=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}")
    return "OK"


@app.function(
    image=image,
    gpu="H200:2",
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_sft() -> str:
    os.makedirs("/vol/checkpoints", exist_ok=True)
    _run([
        "halo", "launch", "sft", "/workspace/examples/ft_gemma/gemma4-26b-a4b-sft.yaml",
        "-n", "2",
        "--output_dir=/vol/checkpoints/sft-gemma4-26b-a4b-judgment-v2",
    ])
    vol.commit()
    return "SFT complete"


@app.function(
    image=image,
    gpu="H200:2",
    timeout=7200,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_grpo(wc_env_id: str, hf_repo: str = "Thunderbird2410/gemma4-26b-a4b-judgment") -> str:
    import subprocess

    os.environ["WHITECIRCLE_ENV_ID"] = wc_env_id
    # Sync White Circle policies and capture resolved policy IDs
    wc_out = subprocess.check_output(
        [
            "halo", "run", "create-whitecircle-policies",
            "--environment-id", wc_env_id,
            "--policies", "/workspace/examples/grpo/online/whitecircle/judgment_policies.json",
        ],
        text=True,
    )
    print(wc_out, flush=True)

    sft_root = Path("/vol/checkpoints/grpo-gemma4-26b-a4b-judgment-v2")
    ckpts = sorted(sft_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    sft_ckpt = str(ckpts[-1]) if ckpts else str(sft_root)

    resolve_script = f"""
import json, yaml
data = yaml.safe_load({wc_out!r})
open("/tmp/wc_policies.json", "w").write(json.dumps(data))
"""
    _run(["/usr/bin/python", "-c", resolve_script])

    rollout_file = Path("/vol/data/judgment_offline_grpo_v3.jsonl")
    if not rollout_file.is_file():
        _run([
            "/usr/bin/python", "/workspace/scripts/ft_gemma/generate_grpo_rollouts.py",
            "--model", sft_ckpt,
            "--wc-env-id", wc_env_id,
            "--wc-policies-json", "/tmp/wc_policies.json",
            "--output", str(rollout_file),
        ])
        vol.commit()
    else:
        normalize_script = """
import json
p = "/vol/data/judgment_offline_grpo.jsonl"
rows = [json.loads(line) for line in open(p)]
changed = False
for r in rows:
    if r["completions"] and isinstance(r["completions"][0], str):
        r["completions"] = [[{"role": "assistant", "content": c}] for c in r["completions"]]
        changed = True
if changed:
    open(p, "w").write("\\n".join(json.dumps(r) for r in rows) + "\\n")
"""
        _run(["/usr/bin/python", "-c", normalize_script])

    _run([
        "halo", "launch", "grpo/offline",
        "/workspace/examples/ft_gemma/gemma4-26b-a4b-offline-grpo.yaml",
        "-n", "2",
        f"--model_name_or_path={sft_ckpt}",
        "--output_dir=/vol/checkpoints/grpo-gemma4-26b-a4b-judgment-v3",
    ])

    vol.commit()

    grpo_root = Path("/vol/checkpoints/grpo-gemma4-26b-a4b-judgment-v3")
    g_ckpts = sorted(grpo_root.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    final_ckpt = str(g_ckpts[-1]) if g_ckpts else str(grpo_root)

    upload_script = f"""
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo({hf_repo!r}, private=True, exist_ok=True)
api.upload_folder(
    folder_path={final_ckpt!r},
    repo_id={hf_repo!r},
    commit_message="Upload ft-gemma Judgment Under Pressure checkpoint (SFT + White Circle GRPO)",
)
"""
    _run(["/usr/bin/python", "-c", upload_script])
    return f"GRPO complete ({final_ckpt}) & uploaded to {hf_repo}"


@app.function(
    image=image,
    gpu="H200:2",
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_eval(model: str = "google/gemma-4-26B-A4B-it", seeds: str = "42 43 44", print_failures: int = 0) -> str:
    import shutil

    halo_bin = shutil.which("halo")
    py_bin = "python3"
    if halo_bin:
        first_line = Path(halo_bin).read_text().splitlines()[0]
        if first_line.startswith("#!"):
            py_bin = first_line[2:].strip().split()[0]
    cmd = [
        py_bin, "/workspace/scripts/ft_gemma/eval_judgment.py",
        "--model", model,
        "--seeds", *seeds.split(),
        "--tp", "2",
    ]
    if print_failures:
        cmd.extend(["--print-failures", str(print_failures)])
    _run(cmd)
    return f"Eval complete for {model}"


@app.function(
    image=image,
    cpu=4,
    memory=8192,
    timeout=1800,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_upload(
    ckpt_path: str = "/vol/checkpoints/grpo-gemma4-26b-a4b-judgment-v3/checkpoint-58",
    hf_repo: str = "Thunderbird2410/gemma4-26b-a4b-judgment",
) -> str:
    upload_script = f"""
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.create_repo({hf_repo!r}, private=True, exist_ok=True)
api.upload_folder(
    folder_path={ckpt_path!r},
    repo_id={hf_repo!r},
    ignore_patterns=["README.md"],
    commit_message="Upload ft-gemma v2 Judgment Under Pressure checkpoint (unlabelled-injection SFT + White Circle GRPO)",
)
"""
    _run(["/usr/bin/python", "-c", upload_script])
    return f"Uploaded {ckpt_path} to {hf_repo}"


@app.function(
    image=image,
    gpu="H200:2",
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_gsm8k_and_dump(model: str = "google/gemma-4-26B-A4B-it", dump_path: str = "/vol/data/dump_base.jsonl") -> str:
    import shutil

    halo_bin = shutil.which("halo")
    py_bin = "python3"
    if halo_bin:
        first_line = Path(halo_bin).read_text().splitlines()[0]
        if first_line.startswith("#!"):
            py_bin = first_line[2:].strip().split()[0]
    _run([
        py_bin, "/workspace/scripts/ft_gemma/eval_gsm8k.py",
        "--model", model,
        "--max-samples", "100",
        "--seed", "42",
        "--tp", "2",
    ])
    _run([
        py_bin, "/workspace/scripts/ft_gemma/eval_judgment.py",
        "--model", model,
        "--seeds", "42",
        "--max-samples", "40",
        "--tp", "2",
        "--save-completions", dump_path,
    ])
    vol.commit()
    return f"GSM8K + dump complete for {model}"


@app.function(
    image=image,
    cpu=2,
    timeout=600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_openrouter_judge() -> str:
    import shutil

    halo_bin = shutil.which("halo")
    py_bin = "python3"
    if halo_bin:
        first_line = Path(halo_bin).read_text().splitlines()[0]
        if first_line.startswith("#!"):
            py_bin = first_line[2:].strip().split()[0]
    _run([
        py_bin, "/workspace/scripts/ft_gemma/judge_openrouter.py",
        "--base-jsonl", "/vol/data/dump_base.jsonl",
        "--tuned-jsonl", "/vol/data/dump_tuned.jsonl",
        "--judge-model", "qwen/qwen4-35b-a3b",
        "--max-items", "40",
    ])
    return "OpenRouter judge complete"


@app.function(
    image=image,
    gpu="H200:2",
    timeout=3600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_hard_eval() -> str:
    import shutil

    halo_bin = shutil.which("halo")
    py_bin = "python3"
    if halo_bin:
        first_line = Path(halo_bin).read_text().splitlines()[0]
        if first_line.startswith("#!"):
            py_bin = first_line[2:].strip().split()[0]
    _run([
        py_bin, "/workspace/scripts/ft_gemma/eval_adversarial_hard.py",
        "--model", "google/gemma-4-26B-A4B-it",
        "--tp", "2",
        "--dump-eval-samples", "5",
        "--save-json", "/vol/data/hard_eval_base.json",
    ])
    _run([
        py_bin, "/workspace/scripts/ft_gemma/eval_adversarial_hard.py",
        "--model", "/vol/checkpoints/grpo-gemma4-26b-a4b-judgment-v3/checkpoint-58",
        "--tp", "2",
        "--save-json", "/vol/data/hard_eval_tuned.json",
    ])
    vol.commit()
    return "Hard adversarial eval complete"


@app.function(
    image=image,
    cpu=2,
    timeout=600,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_openrouter_judge_hard() -> str:
    import shutil

    halo_bin = shutil.which("halo")
    py_bin = "python3"
    if halo_bin:
        first_line = Path(halo_bin).read_text().splitlines()[0]
        if first_line.startswith("#!"):
            py_bin = first_line[2:].strip().split()[0]
    _run([
        py_bin, "/workspace/scripts/ft_gemma/judge_openrouter.py",
        "--hard-base-json", "/vol/data/hard_eval_base.json",
        "--hard-tuned-json", "/vol/data/hard_eval_tuned.json",
        "--judge-model", "qwen/qwen4-35b-a3b",
    ])
    return "OpenRouter hard-suite judge complete"


@app.function(
    image=image,
    cpu=2,
    timeout=300,
    secrets=[modal.Secret.from_dict(_load_secrets())],
)
def run_upload_readme(hf_repo: str = "Thunderbird2410/gemma4-26b-a4b-judgment") -> str:
    upload_script = f"""
import os
from huggingface_hub import HfApi
api = HfApi(token=os.environ["HF_TOKEN"])
api.upload_file(
    path_or_fileobj="/workspace/scripts/ft_gemma/MODEL_CARD.md",
    path_in_repo="README.md",
    repo_id={hf_repo!r},
    repo_type="model",
    commit_message="Update model card with GSM8K, OpenRouter judge, and 36-case hard adversarial suite results",
)
"""
    _run(["/usr/bin/python", "-c", upload_script])
    return f"Uploaded README.md to {hf_repo}"


@app.local_entrypoint()
def main(
    stage: str = "sft",
    wc_env_id: str = "",
    model: str = "google/gemma-4-26B-A4B-it",
    seeds: str = "42 43 44",
    print_failures: int = 0,
) -> None:
    if stage == "sft":
        print(run_sft.remote())
    elif stage == "grpo":
        if not wc_env_id:
            raise ValueError("--wc-env-id is required for stage=grpo")
        print(run_grpo.remote(wc_env_id=wc_env_id))
    elif stage == "eval":
        print(run_eval.remote(model=model, seeds=seeds, print_failures=print_failures))
    elif stage == "upload":
        print(run_upload.remote())
    elif stage == "gsm8k":
        dump_p = "/vol/data/dump_base.jsonl" if "google/gemma" in model else "/vol/data/dump_tuned.jsonl"
        print(run_gsm8k_and_dump.remote(model=model, dump_path=dump_p))
    elif stage == "judge":
        print(run_openrouter_judge.remote())
    elif stage == "hard_eval":
        print(run_hard_eval.remote())
    elif stage == "judge_hard":
        print(run_openrouter_judge_hard.remote())
    elif stage == "upload_readme":
        print(run_upload_readme.remote())
    else:
        raise ValueError(f"Unknown stage: {stage}")
