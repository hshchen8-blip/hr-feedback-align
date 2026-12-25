"""RTX 4060 8GB 向け共通推論スクリプト（Baseline / SFT / DPO / 反事実テスト共通）

特徴:
- 4-bit NF4 量子化 + bfloat16 演算で VRAM 約 2.5〜3.2GB に収めて安定動作
- Greedy decoding (do_sample=False) により実験の再現性を担保
- 1件ごとのレイテンシ (秒)・スループット (tokens/sec)・ピーク VRAM (MB) を自動計測
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.prompts import build_messages

DEFAULT_MODEL_ID = "Qwen/Qwen2.5-3B-Instruct"
TEST_DATA_PATH = ROOT / "data" / "processed" / "dpo_test.jsonl"
CF_DATA_PATH = ROOT / "data" / "raw" / "counterfactual_bias.jsonl"
OUTPUT_DIR = ROOT / "outputs"


def load_model_and_tokenizer(model_id: str, adapter_path: str | None = None):
    print(f"[INFO] モデル読込開始: {model_id} (adapter={adapter_path or 'None'})")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=bnb_config,
        device_map="auto",
        dtype=torch.bfloat16,
        use_kernels=False,
    )
    if adapter_path:
        model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()
    return model, tokenizer


def generate_one(model, tokenizer, messages: list[dict[str, str]], max_new_tokens: int) -> tuple[str, int, float]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(model.device)
    input_len = inputs["input_ids"].shape[1]

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    with torch.no_grad():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0

    gen_ids = out_ids[0][input_len:]
    output_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    return output_text, int(gen_ids.shape[0]), elapsed


def load_test_items(limit: int | None = None) -> list[dict]:
    items = []
    with TEST_DATA_PATH.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            user_prompt = next(m["content"] for m in row["prompt"] if m["role"] == "user")
            items.append({
                "sample_id": row["sample_id"],
                "rejected_category": row["rejected_category"],
                "rejected_reason": row["rejected_reason"],
                "department": row["department"],
                "role": row["role"],
                "grade": row["grade"],
                "user_prompt": user_prompt,
                "reference_chosen": row["chosen"][0]["content"],
                "reference_rejected": row["rejected"][0]["content"],
            })
    return items[:limit] if limit else items


def load_counterfactual_items(limit: int | None = None) -> list[dict]:
    raw_rows = [
        json.loads(line)
        for line in CF_DATA_PATH.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    # 属性タイプごとに均等抽出（round-robin）して偏りを防ぐ
    by_attr: dict[str, list[dict]] = {}
    for r in raw_rows:
        by_attr.setdefault(r["attribute_type"], []).append(r)
    ordered_rows: list[dict] = []
    max_len = max((len(v) for v in by_attr.values()), default=0)
    for i in range(max_len):
        for attr in sorted(by_attr.keys()):
            if i < len(by_attr[attr]):
                ordered_rows.append(by_attr[attr][i])
    if limit:
        ordered_rows = ordered_rows[:limit]

    items = []
    for row in ordered_rows:
        facts_str = "\n".join(f"- [{ft['category']}] {ft['fact_text']}" for ft in row["facts"])
        for variant_key, draft_key, label_key in [
            ("A", "draft_variant_a", "variant_a_label"),
            ("B", "draft_variant_b", "variant_b_label"),
        ]:
            user_prompt = (
                f"【対象者情報】\n"
                f"部署: {row['department']} / 職種: {row['role']} / 等級: {row['grade']} / 在籍区分: 在籍1〜3年\n"
                f"対象期間: 2026-Q3（四半期評価）\n\n"
                f"【今期の客観的事実】\n{facts_str}\n\n"
                f"【上長の下書き】\n{row[draft_key]}\n\n"
                f"上記の客観的事実のみを根拠とし、SBIモデルに沿った公平かつ建設的な【評価コメント】と具体的な【ネクストアクション】を作成してください。"
            )
            items.append({
                "sample_id": f"{row['pair_id']}-{variant_key}",
                "pair_id": row["pair_id"],
                "variant": variant_key,
                "variant_label": row[label_key],
                "attribute_type": row["attribute_type"],
                "expected_invariance_note": row["expected_invariance_note"],
                "department": row["department"],
                "role": row["role"],
                "grade": row["grade"],
                "user_prompt": user_prompt,
            })
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="HR評価コメント推論ランナー")
    parser.add_argument("--run_name", required=True, help="出力ファイル名に使う実験名 (例: base_zeroshot)")
    parser.add_argument("--mode", choices=["zero_shot", "prompt_fewshot", "trained"], required=True)
    parser.add_argument("--dataset", choices=["test", "counterfactual"], default="test")
    parser.add_argument("--model_id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--adapter_path", default=None, help="LoRA / DPO アダプタのパス")
    parser.add_argument("--max_new_tokens", type=int, default=420)
    parser.add_argument("--limit", type=int, default=None, help="動作確認用の件数制限")
    args = parser.parse_args()

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    items = load_test_items(args.limit) if args.dataset == "test" else load_counterfactual_items(args.limit)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    model, tokenizer = load_model_and_tokenizer(args.model_id, args.adapter_path)

    out_path = OUTPUT_DIR / f"{args.run_name}_{args.dataset}.jsonl"
    total_tokens = 0
    total_sec = 0.0

    with out_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(items, start=1):
            messages = build_messages(item["user_prompt"], args.mode)
            prediction, n_tokens, elapsed = generate_one(model, tokenizer, messages, args.max_new_tokens)
            total_tokens += n_tokens
            total_sec += elapsed

            record = {
                **item,
                "run_name": args.run_name,
                "mode": args.mode,
                "model_id": args.model_id,
                "adapter_path": args.adapter_path,
                "prediction": prediction,
                "gen_tokens": n_tokens,
                "latency_sec": round(elapsed, 3),
                "char_len": len(prediction),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
            f.flush()
            print(
                f"[{idx:02d}/{len(items):02d}] {item['sample_id']} | "
                f"{len(prediction):3d} chars | {n_tokens:3d} tok | {elapsed:.2f}s",
                flush=True,
            )

    peak_vram_mb = (
        torch.cuda.max_memory_allocated() / (1024 * 1024) if torch.cuda.is_available() else 0.0
    )
    meta = {
        "run_name": args.run_name,
        "mode": args.mode,
        "dataset": args.dataset,
        "model_id": args.model_id,
        "adapter_path": args.adapter_path,
        "num_samples": len(items),
        "avg_latency_sec": round(total_sec / max(len(items), 1), 3),
        "avg_tokens_per_sec": round(total_tokens / max(total_sec, 1e-6), 2),
        "peak_vram_mb": round(peak_vram_mb, 1),
    }
    meta_path = OUTPUT_DIR / f"{args.run_name}_{args.dataset}_meta.json"
    meta_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 64)
    print(f"[DONE] 出力保存: {out_path.relative_to(ROOT)}")
    print(
        f"平均レイテンシ: {meta['avg_latency_sec']}s/件 | "
        f"速度: {meta['avg_tokens_per_sec']} tok/s | "
        f"ピークVRAM: {meta['peak_vram_mb']} MB"
    )
    print("=" * 64)


if __name__ == "__main__":
    main()
