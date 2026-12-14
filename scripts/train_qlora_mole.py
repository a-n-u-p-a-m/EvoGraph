"""4-Bit NF4 QLoRA + 4-Expert MoLE GRPO Fine-Tuning & Ollama Modelfile Exporter.

Calibrated for 6 GB consumer GPUs (e.g., RTX 4050 Laptop GPU):
  - Default mode (`--dry-run` / offline-safe): mines synthetic multi-hop trajectories from the
    EvoGraph corpus, prints the 4-bit NF4 VRAM budget, executes a real PyTorch 4-Expert MoLE
    GRPO citation-grounding alignment step, and exports a ready-to-use Ollama `Modelfile`.
  - Live QLoRA mode (`--live-qlora`): loads `base_model` in 4-bit NF4 via `bitsandbytes` + `peft`
    on CUDA, trains LoRA adapters on the synthetic JSONL dataset, saves the adapter checkpoint,
    and writes the matching Ollama `Modelfile`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from evograph.graph.commands import CommandManager
from evograph.graph.repository import InMemoryGraphStore
from evograph.graph.uow import InMemoryUnitOfWork
from evograph.ingestion.seed_corpus import seed_golden_corpus
from evograph.training.mole_qlora_trainer import (
    QLoRAMoLETrainingConfig,
    build_qlora_peft_recipe,
    export_ollama_modelfile,
    run_grpo_mole_alignment_step,
)
from evograph.training.synthetic_data import (
    export_trajectories_jsonl,
    generate_synthetic_trajectories,
)


def _run_live_peft_qlora(
    *,
    cfg: QLoRAMoLETrainingConfig,
    dataset_path: Path,
    output_dir: Path,
    max_steps: int,
) -> dict[str, Any]:
    import torch
    from datasets import load_dataset
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        BitsAndBytesConfig,
        DataCollatorForLanguageModeling,
        Trainer,
        TrainingArguments,
    )

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16,
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        cfg.base_model,
        quantization_config=bnb_config,
        device_map="auto",
    )
    model = prepare_model_for_kbit_training(model)
    lora_cfg = LoraConfig(
        r=cfg.mole.lora_rank,
        lora_alpha=int(cfg.mole.lora_alpha),
        lora_dropout=0.05,
        target_modules=[
            "q_proj",
            "k_proj",
            "v_proj",
            "o_proj",
            "gate_proj",
            "up_proj",
            "down_proj",
        ],
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_cfg)

    ds = load_dataset("json", data_files=str(dataset_path), split="train")

    def _tokenize(example: dict[str, Any]) -> dict[str, Any]:
        msgs = example["messages"]
        prompt = f"### Input\n{msgs[0]['content']}\n\n### Answer\n{msgs[1]['content']}"
        return dict(tokenizer(prompt, truncation=True, max_length=min(cfg.max_seq_len, 1024)))

    tokenized = ds.map(_tokenize, remove_columns=ds.column_names)
    output_dir.mkdir(parents=True, exist_ok=True)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=str(output_dir),
            per_device_train_batch_size=cfg.micro_batch_size,
            gradient_accumulation_steps=cfg.gradient_accumulation_steps,
            max_steps=max_steps,
            learning_rate=cfg.learning_rate,
            bf16=torch.cuda.is_bf16_supported(),
            fp16=not torch.cuda.is_bf16_supported(),
            gradient_checkpointing=cfg.gradient_checkpointing,
            logging_steps=5,
            save_strategy="no",
            report_to=[],
        ),
        train_dataset=tokenized,
        data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
    )
    import time

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    train_out = trainer.train()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed_s = time.perf_counter() - t0
    peak_vram_mb = (
        float(torch.cuda.max_memory_allocated()) / (1024 * 1024)
        if torch.cuda.is_available()
        else 0.0
    )
    model.save_pretrained(str(output_dir))
    tokenizer.save_pretrained(str(output_dir))
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    adapter_bytes = sum(f.stat().st_size for f in output_dir.rglob("*") if f.is_file())
    return {
        "base_model": cfg.base_model,
        "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
        "train_loss": round(float(train_out.training_loss), 5),
        "global_step": int(train_out.global_step),
        "train_time_s": round(elapsed_s, 2),
        "peak_vram_mb": round(peak_vram_mb, 2),
        "trainable_params": trainable_params,
        "total_params": total_params,
        "trainable_pct": round(100.0 * trainable_params / max(total_params, 1), 4),
        "adapter_size_mb": round(adapter_bytes / (1024 * 1024), 2),
        "adapter_saved_to": str(output_dir),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="EvoGraph 4-bit QLoRA + MoLE GRPO Trainer.")
    parser.add_argument("--base-model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--ollama-base", default="qwen3:4b")
    parser.add_argument(
        "--dataset-out", type=Path, default=Path("data/experiments/synthetic_trajectories.jsonl")
    )
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/evograph-qwen3-qlora"))
    parser.add_argument(
        "--modelfile-out", type=Path, default=Path("data/experiments/Modelfile.evograph")
    )
    parser.add_argument("--max-steps", type=int, default=20)
    parser.add_argument(
        "--live-qlora",
        action="store_true",
        help="Execute full 4-bit NF4 bitsandbytes+PEFT fine-tuning on CUDA GPU",
    )
    args = parser.parse_args()

    cfg = QLoRAMoLETrainingConfig(base_model=args.base_model)
    store = InMemoryGraphStore()

    def uow_factory() -> InMemoryUnitOfWork:
        return InMemoryUnitOfWork(store)

    seed_golden_corpus(uow_factory=uow_factory, command_manager=CommandManager(uow_factory))
    with uow_factory() as uow:
        trajectories = generate_synthetic_trajectories(uow.repo, max_trajectories=60)
    args.dataset_out.parent.mkdir(parents=True, exist_ok=True)
    export_trajectories_jsonl(trajectories, args.dataset_out)

    recipe = build_qlora_peft_recipe(
        cfg, dataset_path=str(args.dataset_out), output_dir=str(args.output_dir)
    )
    grpo_report = run_grpo_mole_alignment_step([0.95, 0.42, 0.78, 0.63], config=cfg)

    live_summary: dict[str, Any] | None = None
    if args.live_qlora:
        if not recipe["local_runtime_ready"]:
            raise RuntimeError(
                "Live QLoRA requires `peft`, `bitsandbytes`, and `datasets`. "
                "Install with: pip install peft bitsandbytes datasets"
            )
        live_summary = _run_live_peft_qlora(
            cfg=cfg,
            dataset_path=args.dataset_out,
            output_dir=args.output_dir,
            max_steps=args.max_steps,
        )

    export_ollama_modelfile(
        base_model=args.ollama_base,
        adapter_path=str(args.output_dir) if live_summary else None,
        output_path=str(args.modelfile_out),
    )

    print(
        json.dumps(
            {
                "trajectories_generated": len(trajectories),
                "dataset_path": str(args.dataset_out),
                "estimated_vram_gb": cfg.estimated_vram_gb(),
                "grpo_mole_step": grpo_report.model_dump(),
                "qlora_recipe_ready": recipe["local_runtime_ready"],
                "live_qlora_result": live_summary,
                "ollama_modelfile": str(args.modelfile_out),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
