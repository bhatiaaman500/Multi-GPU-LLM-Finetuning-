"""
train.py — Main Training Script for Multi-GPU LLM Fine-Tuning
==============================================================
Supports:
    - LoRA / QLoRA fine-tuning via PEFT
    - 4-bit / 8-bit quantization via BitsAndBytes
    - Multi-GPU training via FSDP or DDP (PyTorch Distributed)
    - Unsloth for faster single-GPU training
    - Flash Attention 2
    - Checkpoint resuming
    - ChatML and Zephyr chat templates

Usage:
    # Single GPU
    python train.py --model_name_or_path meta-llama/Llama-2-7b-hf \
                    --dataset_name timdettmers/openassistant-guanaco \
                    --output_dir ./output

    # Multi-GPU (4 GPUs)
    torchrun --nproc_per_node=4 train.py \
             --model_name_or_path meta-llama/Llama-2-7b-hf \
             --dataset_name timdettmers/openassistant-guanaco \
             --output_dir ./output

    # From JSON config
    python train.py config.json
"""

import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Optional

from transformers import HfArgumentParser, TrainingArguments, set_seed
from trl import SFTTrainer

from utils import create_and_prepare_model, create_datasets

# ---------------------------------------------------------------------------
# Logging setup
# ---------------------------------------------------------------------------
logging.basicConfig(
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
    level=logging.INFO,
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Argument Dataclasses
# ---------------------------------------------------------------------------
@dataclass
class ModelArguments:
    """
    Arguments for selecting and configuring the model, tokenizer,
    quantization, LoRA, and chat template format.
    """

    model_name_or_path: str = field(
        metadata={"help": "Path to pretrained model or HuggingFace Hub model identifier."}
    )
    chat_template_format: Optional[str] = field(
        default="none",
        metadata={
            "help": (
                "Chat template format to apply. Options: 'chatml' | 'zephyr' | 'none'. "
                "Pass 'none' if the dataset is already formatted."
            )
        },
    )
    # ── LoRA ────────────────────────────────────────────────────────────────
    lora_alpha: Optional[int] = field(
        default=16,
        metadata={"help": "LoRA scaling factor. Higher = stronger adaptation."},
    )
    lora_dropout: Optional[float] = field(
        default=0.1,
        metadata={"help": "Dropout probability on LoRA layers."},
    )
    lora_r: Optional[int] = field(
        default=64,
        metadata={
            "help": (
                "LoRA rank. Higher = more parameters trained. "
                "Recommended: 8-16 for most tasks, 32-64 for complex tasks."
            )
        },
    )
    lora_target_modules: Optional[str] = field(
        default="q_proj,k_proj,v_proj,o_proj,down_proj,up_proj,gate_proj",
        metadata={"help": "Comma-separated list of modules to apply LoRA to, or 'all-linear'."},
    )
    # ── Quantization ────────────────────────────────────────────────────────
    use_nested_quant: Optional[bool] = field(
        default=False,
        metadata={"help": "Enable double (nested) quantization for 4-bit models."},
    )
    bnb_4bit_compute_dtype: Optional[str] = field(
        default="float16",
        metadata={"help": "Compute dtype for 4-bit quantization. E.g. 'float16' or 'bfloat16'."},
    )
    bnb_4bit_quant_storage_dtype: Optional[str] = field(
        default="uint8",
        metadata={"help": "Storage dtype for 4-bit quantized weights."},
    )
    bnb_4bit_quant_type: Optional[str] = field(
        default="nf4",
        metadata={"help": "Quantization type: 'nf4' (recommended) or 'fp4'."},
    )
    use_flash_attn: Optional[bool] = field(
        default=False,
        metadata={"help": "Enable Flash Attention 2 (requires compatible GPU)."},
    )
    use_peft_lora: Optional[bool] = field(
        default=False,
        metadata={"help": "Enable PEFT LoRA fine-tuning."},
    )
    use_8bit_quantization: Optional[bool] = field(
        default=False,
        metadata={"help": "Load model in 8-bit precision."},
    )
    use_4bit_quantization: Optional[bool] = field(
        default=False,
        metadata={"help": "Load model in 4-bit precision (QLoRA)."},
    )
    use_reentrant: Optional[bool] = field(
        default=False,
        metadata={"help": "Use reentrant gradient checkpointing. See PyTorch docs."},
    )
    use_unsloth: Optional[bool] = field(
        default=False,
        metadata={"help": "Enable Unsloth for faster single-GPU training (incompatible with multi-GPU)."},
    )


@dataclass
class DataTrainingArguments:
    """
    Arguments for dataset loading, preprocessing, and sequence configuration.
    """

    dataset_name: Optional[str] = field(
        default="timdettmers/openassistant-guanaco",
        metadata={"help": "HuggingFace Hub dataset name or local path."},
    )
    packing: Optional[bool] = field(
        default=False,
        metadata={"help": "Pack multiple short samples into one sequence for efficiency."},
    )
    dataset_text_field: str = field(
        default="text",
        metadata={"help": "Column name in the dataset to use as training text."},
    )
    max_seq_length: Optional[int] = field(
        default=512,
        metadata={"help": "Maximum token sequence length. Longer sequences are truncated."},
    )
    append_concat_token: Optional[bool] = field(
        default=False,
        metadata={"help": "Append eos_token_id at the end of each packed sample."},
    )
    add_special_tokens: Optional[bool] = field(
        default=False,
        metadata={"help": "Add special tokens to each packed sample."},
    )
    splits: Optional[str] = field(
        default="train,test",
        metadata={"help": "Comma-separated dataset splits to load. E.g. 'train,test' or 'train,validation'."},
    )
    test_size: Optional[float] = field(
        default=0.1,
        metadata={"help": "Fraction of training data to use for validation if no test split exists."},
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main(model_args: ModelArguments, data_args: DataTrainingArguments, training_args: TrainingArguments):
    """
    Full fine-tuning pipeline:
        1. Set seed
        2. Load model + tokenizer (with optional quantization & LoRA)
        3. Load & preprocess datasets
        4. Configure and run SFTTrainer
        5. Save the final model

    Args:
        model_args:    ModelArguments instance.
        data_args:     DataTrainingArguments instance.
        training_args: HuggingFace TrainingArguments instance.
    """
    logger.info("=" * 60)
    logger.info("  Multi-GPU LLM Fine-Tuning")
    logger.info("=" * 60)
    logger.info(f"  Model      : {model_args.model_name_or_path}")
    logger.info(f"  Dataset    : {data_args.dataset_name}")
    logger.info(f"  Output dir : {training_args.output_dir}")
    logger.info(f"  LoRA       : {model_args.use_peft_lora} (r={model_args.lora_r})")
    logger.info(f"  4-bit      : {model_args.use_4bit_quantization}")
    logger.info(f"  8-bit      : {model_args.use_8bit_quantization}")
    logger.info(f"  Unsloth    : {model_args.use_unsloth}")
    logger.info("=" * 60)

    # ── Reproducibility ────────────────────────────────────────────────────
    set_seed(training_args.seed)

    # ── Model ──────────────────────────────────────────────────────────────
    model, peft_config, tokenizer = create_and_prepare_model(model_args, data_args, training_args)

    # ── Gradient checkpointing ─────────────────────────────────────────────
    # use_cache is incompatible with gradient checkpointing
    model.config.use_cache = not training_args.gradient_checkpointing
    if training_args.gradient_checkpointing:
        logger.warning(
            "Gradient checkpointing is ON — disabling model cache (use_cache=False)."
        )

    # Unsloth handles its own gradient checkpointing internally
    training_args.gradient_checkpointing = (
        training_args.gradient_checkpointing and not model_args.use_unsloth
    )
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": model_args.use_reentrant}

    # ── Datasets ───────────────────────────────────────────────────────────
    train_dataset, eval_dataset = create_datasets(
        tokenizer,
        data_args,
        training_args,
        apply_chat_template=model_args.chat_template_format != "none",
    )

    # Warn if evaluation will be silently skipped
    if eval_dataset is not None and training_args.eval_strategy == "no":
        logger.warning(
            "eval_dataset is provided but eval_strategy='no'. "
            "Evaluation will NOT run. Pass --eval_strategy steps|epoch to enable."
        )

    # ── Trainer ────────────────────────────────────────────────────────────
    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config,
        packing=data_args.packing,
        dataset_kwargs={
            "append_concat_token": data_args.append_concat_token,
            "add_special_tokens": data_args.add_special_tokens,
        },
        dataset_text_field=data_args.dataset_text_field,
        max_seq_length=data_args.max_seq_length,
    )

    # Print model architecture (via accelerator to avoid duplicate output on multi-GPU)
    trainer.accelerator.print(f"\nModel architecture:\n{trainer.model}\n")

    # FIX: removed parentheses from the string — was never executing before
    if hasattr(trainer.model, "print_trainable_parameters"):
        trainer.model.print_trainable_parameters()

    # ── Train ──────────────────────────────────────────────────────────────
    checkpoint = None
    if training_args.resume_from_checkpoint is not None:
        checkpoint = training_args.resume_from_checkpoint
        logger.info(f"Resuming from checkpoint: {checkpoint}")

    logger.info("Starting training...")
    trainer.train(resume_from_checkpoint=checkpoint)
    logger.info("Training complete.")

    # ── Save ───────────────────────────────────────────────────────────────
    # FSDP requires explicitly gathering the full state dict before saving
    if trainer.is_fsdp_enabled:
        logger.info("FSDP enabled — setting FULL_STATE_DICT before saving.")
        trainer.accelerator.state.fsdp_plugin.set_state_dict_type("FULL_STATE_DICT")

    trainer.save_model()
    logger.info(f"Model saved to: {training_args.output_dir}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    parser = HfArgumentParser((ModelArguments, DataTrainingArguments, TrainingArguments))

    if len(sys.argv) == 2 and sys.argv[1].endswith(".json"):
        # Load arguments from a JSON config file
        json_path = os.path.abspath(sys.argv[1])
        if not os.path.exists(json_path):
            raise FileNotFoundError(f"Config file not found: {json_path}")
        logger.info(f"Loading arguments from JSON config: {json_path}")
        model_args, data_args, training_args = parser.parse_json_file(json_file=json_path)
    else:
        model_args, data_args, training_args = parser.parse_args_into_dataclasses()

    main(model_args, data_args, training_args)
