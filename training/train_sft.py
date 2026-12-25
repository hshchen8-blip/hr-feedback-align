r"""Stage 1: QLoRA SFT 学習スクリプト（RTX 4060 8GB / TRL 1.20 対応）

使い方:
    .\.venv\Scripts\python.exe training\train_sft.py --config training\configs\sft.yaml

設計ポイント:
1. prompt / completion 形式に変換し completion_only_loss=True を有効化:
   プロンプト部分ではなく「アシスタントが生成する HR 評価コメント部分」だけに Loss を計算する。
2. 4-bit NF4 + paged_adamw_8bit + gradient_checkpointing + bf16 で 8GB VRAM に収める。
3. 学習後に CPU 上で SFT LoRA をマージした checkpoints/sft_merged を出力し、
   Stage 2 (DPO) の正確な参照ポリシー (pi_ref = pi_SFT) として使えるようにする。
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import SFTConfig, SFTTrainer

ROOT = Path(__file__).resolve().parent.parent


def load_sft_dataset(jsonl_path: Path) -> Dataset:
    """messages 形式を prompt / completion 形式へ変換（completion_only_loss 用）"""
    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            msgs = row["messages"]
            prompt_msgs = [m for m in msgs if m["role"] != "assistant"]
            completion_msgs = [m for m in msgs if m["role"] == "assistant"]
            records.append({
                "prompt": prompt_msgs,
                "completion": completion_msgs,
            })
    return Dataset.from_list(records)


def merge_sft_on_cpu(model_id: str, adapter_dir: Path, merged_dir: Path, tokenizer) -> None:
    """Stage 2 (DPO) で正確な pi_ref = pi_SFT を使うため、CPU メモリ上で安全に LoRA をマージ保存する"""
    print(f"\n[INFO] Stage 2 (DPO) 用に SFT アダプタを CPU 上でマージ中 -> {merged_dir}", flush=True)
    merged_dir.mkdir(parents=True, exist_ok=True)
    base_cpu = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        device_map="cpu",
        low_cpu_mem_usage=True,
        use_kernels=False,
    )
    peft_cpu = PeftModel.from_pretrained(base_cpu, str(adapter_dir))
    merged = peft_cpu.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_dir))
    del merged, peft_cpu, base_cpu
    gc.collect()
    print(f"[OK] マージ済み SFT モデル保存完了: {merged_dir}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: QLoRA SFT 学習")
    parser.add_argument("--config", default="training/configs/sft.yaml")
    parser.add_argument("--max_steps", type=int, default=-1, help="動作確認用のステップ数制限 (-1 で全学習)")
    parser.add_argument("--skip_merge", action="store_true", help="CPU マージをスキップ（スモークテスト用）")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    lcfg = cfg["lora"]

    output_dir = ROOT / cfg["output_dir"]
    merged_dir = ROOT / cfg["merged_output_dir"]
    logging_dir = ROOT / cfg["logging_dir"]
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(logging_dir)

    print("=" * 68, flush=True)
    print(f"[STAGE 1: SFT] run_name={cfg['run_name']} | model={cfg['model_id']}", flush=True)
    print("=" * 68, flush=True)

    train_ds = load_sft_dataset(ROOT / cfg["train_file"])
    val_ds = load_sft_dataset(ROOT / cfg["val_file"])
    print(f"[INFO] Train: {len(train_ds)} 件 | Val: {len(val_ds)} 件", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(cfg["model_id"])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(
        cfg["model_id"],
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=tcfg["gradient_checkpointing"]
    )

    peft_config = LoraConfig(
        r=lcfg["r"],
        lora_alpha=lcfg["lora_alpha"],
        lora_dropout=lcfg["lora_dropout"],
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=lcfg["target_modules"],
    )

    sft_args = SFTConfig(
        output_dir=str(output_dir),
        num_train_epochs=tcfg["num_train_epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=float(tcfg["learning_rate"]),
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        warmup_steps=tcfg["warmup_steps"],
        weight_decay=tcfg["weight_decay"],
        max_length=tcfg["max_length"],
        completion_only_loss=True,
        optim=tcfg["optim"],
        bf16=tcfg["bf16"],
        gradient_checkpointing=tcfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=tcfg["logging_steps"],
        eval_strategy=tcfg["eval_strategy"],
        save_strategy=tcfg["save_strategy"],
        save_total_limit=2,
        report_to=["tensorboard"],
        seed=tcfg["seed"],
        remove_unused_columns=False,
    )

    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    t0 = time.perf_counter()
    train_result = trainer.train()
    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "run_name": cfg["run_name"],
        "train_loss": round(float(train_result.training_loss), 4),
        "train_runtime_sec": round(elapsed, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "global_step": int(train_result.global_step),
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print("\n" + "=" * 68, flush=True)
    print(
        f"[DONE] SFT 完了 | loss={summary['train_loss']} | "
        f"時間={summary['train_runtime_sec']}s | Peak VRAM={summary['peak_vram_mb']} MB",
        flush=True,
    )
    print(f"       Adapter 保存先: {output_dir}", flush=True)
    print("=" * 68, flush=True)

    # GPU メモリを解放してから CPU 上でマージ
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if not args.skip_merge:
        merge_sft_on_cpu(cfg["model_id"], output_dir, merged_dir, tokenizer)


if __name__ == "__main__":
    main()
