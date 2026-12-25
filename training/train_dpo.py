r"""Stage 2: QLoRA DPO (Direct Preference Optimization) 学習スクリプト（RTX 4060 8GB / TRL 1.20 対応）

使い方:
    .\.venv\Scripts\python.exe training\train_dpo.py --config training\configs\dpo_beta01.yaml
    .\.venv\Scripts\python.exe training\train_dpo.py --config training\configs\dpo_beta005.yaml

設計ポイント:
1. Stage 1 でマージした checkpoints/sft_merged を 4-bit で読み込み、新規 LoRA を適用:
   ref_model=None 時にアダプタを無効化すると正確に pi_SFT が参照モデルになる。
2. precompute_ref_log_probs=True を有効化し、学習開始前に参照ログ確率を一括キャッシュ:
   8GB VRAM でも OOM せずに安定して DPO の逆伝播を回せる。
3. TensorBoard に rewards/chosen, rewards/rejected, rewards/margins, rewards/accuracies を記録し、
   beta=0.1 vs beta=0.05 の挙動差をグラフで比較可能にする。
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import yaml
from datasets import Dataset
from peft import LoraConfig, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parent.parent


def load_dpo_dataset(jsonl_path: Path) -> Dataset:
    records = []
    with jsonl_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            records.append({
                "prompt": row["prompt"],
                "chosen": row["chosen"],
                "rejected": row["rejected"],
            })
    return Dataset.from_list(records)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: QLoRA DPO 学習")
    parser.add_argument("--config", default="training/configs/dpo_beta01.yaml")
    parser.add_argument("--max_steps", type=int, default=-1, help="動作確認用のステップ数制限 (-1 で全学習)")
    parser.add_argument("--base_model", default=None, help="ベースモデル上書き（スモークテスト用）")
    args = parser.parse_args()

    cfg = yaml.safe_load((ROOT / args.config).read_text(encoding="utf-8"))
    tcfg = cfg["training"]
    lcfg = cfg["lora"]

    if args.base_model:
        base_model_str = args.base_model
    else:
        base_model_path = ROOT / cfg["base_model_path"]
        if not base_model_path.exists():
            raise FileNotFoundError(
                f"SFT マージ済みモデルが見つかりません: {base_model_path}\n"
                f"先に Stage 1 (training/train_sft.py) を完了させてください。"
            )
        base_model_str = str(base_model_path)

    output_dir = ROOT / cfg["output_dir"]
    logging_dir = ROOT / cfg["logging_dir"]
    os.environ["TENSORBOARD_LOGGING_DIR"] = str(logging_dir)

    print("=" * 68, flush=True)
    print(
        f"[STAGE 2: DPO] run_name={cfg['run_name']} | beta={tcfg['beta']} | "
        f"lr={tcfg['learning_rate']} | base={cfg['base_model_path']}",
        flush=True,
    )
    print("=" * 68, flush=True)

    train_ds = load_dpo_dataset(ROOT / cfg["train_file"])
    val_ds = load_dpo_dataset(ROOT / cfg["val_file"])
    print(f"[INFO] Train: {len(train_ds)} ペア | Val: {len(val_ds)} ペア", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(base_model_str)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(
        base_model_str,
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

    dpo_args = DPOConfig(
        output_dir=str(output_dir),
        beta=float(tcfg["beta"]),
        loss_type=tcfg["loss_type"],
        num_train_epochs=tcfg["num_train_epochs"],
        max_steps=args.max_steps,
        per_device_train_batch_size=tcfg["per_device_train_batch_size"],
        per_device_eval_batch_size=tcfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=tcfg["gradient_accumulation_steps"],
        learning_rate=float(tcfg["learning_rate"]),
        lr_scheduler_type=tcfg["lr_scheduler_type"],
        warmup_steps=tcfg["warmup_steps"],
        max_length=tcfg["max_length"],
        optim=tcfg["optim"],
        bf16=tcfg["bf16"],
        gradient_checkpointing=tcfg["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False},
        precompute_ref_log_probs=tcfg["precompute_ref_log_probs"],
        precompute_ref_batch_size=tcfg["precompute_ref_batch_size"],
        logging_steps=tcfg["logging_steps"],
        eval_strategy=tcfg["eval_strategy"],
        save_strategy=tcfg["save_strategy"],
        save_total_limit=2,
        report_to=["tensorboard"],
        seed=tcfg["seed"],
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    t0 = time.perf_counter()
    train_result = trainer.train()
    eval_metrics = trainer.evaluate()
    elapsed = time.perf_counter() - t0
    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))

    summary = {
        "run_name": cfg["run_name"],
        "beta": tcfg["beta"],
        "train_loss": round(float(train_result.training_loss), 4),
        "eval_loss": round(float(eval_metrics.get("eval_loss", 0.0)), 4),
        "eval_rewards_accuracies": round(float(eval_metrics.get("eval_rewards/accuracies", 0.0)), 4),
        "eval_rewards_margins": round(float(eval_metrics.get("eval_rewards/margins", 0.0)), 4),
        "train_runtime_sec": round(elapsed, 1),
        "peak_vram_mb": round(peak_vram_mb, 1),
        "global_step": int(train_result.global_step),
    }
    (output_dir / "train_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 68, flush=True)
    print(
        f"[DONE] DPO ({cfg['run_name']}) 完了 | "
        f"train_loss={summary['train_loss']} | eval_acc={summary['eval_rewards_accuracies']} | "
        f"eval_margin={summary['eval_rewards_margins']} | "
        f"時間={summary['train_runtime_sec']}s | Peak VRAM={summary['peak_vram_mb']} MB",
        flush=True,
    )
    print(f"       Adapter 保存先: {output_dir}", flush=True)
    print("=" * 68, flush=True)


if __name__ == "__main__":
    main()
