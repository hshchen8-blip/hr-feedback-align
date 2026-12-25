r"""Hugging Face Hub へ DPO LoRA（またはマージ済みモデル）をアップロードするスクリプト

事前準備（1回だけ）:
    .\.venv\Scripts\python.exe -m pip install -U huggingface_hub
    .\.venv\Scripts\hf.exe auth login

使い方:
    # 1. 軽量な DPO 学習済みモデル（SFT+DPO 統合版）を作成して HF Hub へアップロード
    .\.venv\Scripts\python.exe scripts\push_model_to_hf.py --repo_id <あなたのHFユーザー名>/qwen25-3b-hr-feedback-dpo
"""

from __future__ import annotations

import argparse
import gc
from pathlib import Path

import torch
from huggingface_hub import HfApi
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
SFT_MERGED_DIR = ROOT / "checkpoints" / "sft_merged"
DPO_ADAPTER_DIR = ROOT / "checkpoints" / "dpo_beta01"
FINAL_MERGED_DIR = ROOT / "checkpoints" / "dpo_final_merged"


def merge_final_dpo_on_cpu() -> Path:
    if (FINAL_MERGED_DIR / "config.json").exists():
        print(f"[INFO] 既存の最終マージモデルを使用: {FINAL_MERGED_DIR}")
        return FINAL_MERGED_DIR

    if not SFT_MERGED_DIR.exists() or not DPO_ADAPTER_DIR.exists():
        raise FileNotFoundError("先に Phase 3 の SFT と DPO (beta=0.1) 学習を完了してください。")

    print("[INFO] CPU 上で sft_merged + dpo_beta01 を最終マージ中（約30秒）...", flush=True)
    FINAL_MERGED_DIR.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained(str(SFT_MERGED_DIR))
    base_cpu = AutoModelForCausalLM.from_pretrained(
        str(SFT_MERGED_DIR),
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    peft_cpu = PeftModel.from_pretrained(base_cpu, str(DPO_ADAPTER_DIR))
    merged = peft_cpu.merge_and_unload()
    merged.save_pretrained(str(FINAL_MERGED_DIR), safe_serialization=True)
    tokenizer.save_pretrained(str(FINAL_MERGED_DIR))
    del merged, peft_cpu, base_cpu
    gc.collect()
    print(f"[OK] 最終マージモデル保存完了: {FINAL_MERGED_DIR}", flush=True)
    return FINAL_MERGED_DIR


def main() -> None:
    parser = argparse.ArgumentParser(description="学習済み HR DPO モデルを Hugging Face Hub へ公開")
    parser.add_argument("--repo_id", required=True, help="例: your-username/qwen25-3b-hr-feedback-dpo")
    parser.add_argument("--private", action="store_true", help="非公開リポジトリにする場合")
    args = parser.parse_args()

    model_dir = merge_final_dpo_on_cpu()
    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", private=args.private, exist_ok=True)
    print(f"[INFO] アップロード開始 -> https://huggingface.co/{args.repo_id}", flush=True)
    api.upload_folder(
        folder_path=str(model_dir),
        repo_id=args.repo_id,
        repo_type="model",
        commit_message="Upload Qwen2.5-3B-Instruct HR Feedback SFT+DPO (beta=0.1) merged model",
    )
    print(f"[DONE] アップロード完了！ https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
