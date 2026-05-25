"""
utils.py — Model & Dataset Utilities for Multi-GPU LLM Fine-Tuning
===================================================================
Provides:
    - Chat template definitions (ChatML, Zephyr)
    - Dataset loading and preprocessing
    - Model loading with quantization (4-bit / 8-bit)
    - LoRA / QLoRA PEFT configuration
    - Tokenizer setup with special tokens
"""

import logging
import os
from enum import Enum

import torch
from datasets import DatasetDict, load_dataset, load_from_disk
from datasets.builder import DatasetGenerationError
from peft import LoraConfig
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Chat Templates
# ---------------------------------------------------------------------------
DEFAULT_CHATML_CHAT_TEMPLATE = (
    "{% for message in messages %}\n"
    "{{'' + message['role'] + '\n' + message['content'] + '' + '\n'}}"
    "{% if loop.last and add_generation_prompt %}{{'assistant\n'}}{% endif %}"
    "{% endfor %}"
)

DEFAULT_ZEPHYR_CHAT_TEMPLATE = (
    "{% for message in messages %}\n"
    "{% if message['role'] == 'user' %}\n"
    "{{ '\n' + message['content'] + eos_token }}\n"
    "{% elif message['role'] == 'system' %}\n"
    "{{ '\n' + message['content'] + eos_token }}\n"
    "{% elif message['role'] == 'assistant' %}\n"
    "{{ '\n' + message['content'] + eos_token }}\n"
    "{% endif %}\n"
    "{% if loop.last and add_generation_prompt %}\n"
    "{{ '' }}\n"
    "{% endif %}\n"
    "{% endfor %}"
)


# ---------------------------------------------------------------------------
# Special Token Enums
# ---------------------------------------------------------------------------
class ZephyrSpecialTokens(str, Enum):
    """Special tokens for the Zephyr chat format."""
    user      = "<|user|>"
    assistant = "<|assistant|>"
    system    = "<|system|>"
    eos_token = "</s>"
    bos_token = "<s>"
    pad_token = "<pad>"

    @classmethod
    def list(cls):
        """Return all token values as a list."""
        return [c.value for c in cls]


class ChatmlSpecialTokens(str, Enum):
    """Special tokens for the ChatML chat format."""
    user      = "<|im_start|>user"
    assistant = "<|im_start|>assistant"
    system    = "<|im_start|>system"
    eos_token = "<|im_end|>"
    bos_token = "<s>"
    pad_token = "<pad>"

    @classmethod
    def list(cls):
        """Return all token values as a list."""
        return [c.value for c in cls]


# ---------------------------------------------------------------------------
# Helper
# ---------------------------------------------------------------------------
def _parse_lora_modules(modules_str: str):
    """
    Parse LoRA target modules from a comma-separated string.

    Args:
        modules_str: Either 'all-linear' or a comma-separated list
                     e.g. 'q_proj,k_proj,v_proj'

    Returns:
        str | list[str]
    """
    if modules_str == "all-linear":
        return modules_str
    return [m.strip() for m in modules_str.split(",")]


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
def create_datasets(tokenizer, data_args, training_args, apply_chat_template=False):
    """
    Load and preprocess train/validation datasets.

    Args:
        tokenizer:            HuggingFace tokenizer instance.
        data_args:            DataTrainingArguments dataclass.
        training_args:        HuggingFace TrainingArguments dataclass.
        apply_chat_template:  If True, formats Q&A pairs using the tokenizer's
                              chat template before training.

    Returns:
        tuple[Dataset, Dataset]: (train_dataset, eval_dataset)
    """
    def preprocess(samples):
        """Format raw Q&A pairs into chat-template strings."""
        batch = []
        for question, answer in zip(samples["question"], samples["answer"]):
            conversation = [
                {"role": "user",      "content": question.strip()},
                {"role": "assistant", "content": answer.strip()},
            ]
            batch.append(tokenizer.apply_chat_template(conversation, tokenize=False))
        return {"content": batch}

    # ── Load each split ────────────────────────────────────────────────────
    raw_datasets = DatasetDict()
    for split in data_args.splits.split(","):
        split = split.strip()
        try:
            logger.info(f"Loading split '{split}' from Hub: {data_args.dataset_name}")
            dataset = load_dataset(data_args.dataset_name, split=split)
        except DatasetGenerationError:
            local_path = os.path.join(data_args.dataset_name, split)
            logger.info(f"Hub load failed — trying local path: {local_path}")
            dataset = load_from_disk(local_path)
        raw_datasets[split] = dataset

    # ── Apply chat template ────────────────────────────────────────────────
    if apply_chat_template:
        # Use the first available split's column names for removal
        first_split = next(iter(raw_datasets))
        raw_datasets = raw_datasets.map(
            preprocess,
            batched=True,
            remove_columns=raw_datasets[first_split].column_names,
        )

    # ── Train / validation split ───────────────────────────────────────────
    train_data = raw_datasets.get("train")
    valid_data = raw_datasets.get("test", None)

    if train_data is None:
        raise ValueError("Dataset must contain a 'train' split.")

    if valid_data is None:
        test_size = getattr(data_args, "test_size", 0.1)
        logger.warning(
            f"No 'test' split found — creating validation set "
            f"from {test_size * 100:.0f}% of training data."
        )
        split_result = train_data.train_test_split(test_size=test_size, seed=training_args.seed)
        train_data = split_result["train"]
        valid_data = split_result["test"]

    logger.info(f"Train samples : {len(train_data)}")
    logger.info(f"Eval  samples : {len(valid_data)}")
    return train_data, valid_data


# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
def create_and_prepare_model(args, data_args, training_args):
    """
    Load a pretrained causal LM with optional quantization and LoRA adapters.

    Args:
        args:          ModelArguments dataclass.
        data_args:     DataTrainingArguments dataclass.
        training_args: HuggingFace TrainingArguments dataclass.

    Returns:
        tuple: (model, peft_config, tokenizer)
            - model:       The loaded (and optionally quantized/patched) model.
            - peft_config: LoraConfig if LoRA is enabled, else None.
            - tokenizer:   Configured tokenizer with correct special tokens.

    Raises:
        NotImplementedError: If Unsloth is used with distributed training.
    """
    if args.use_unsloth:
        from unsloth import FastLanguageModel  # noqa: F401 — imported for side-effects

    # ── Guard: Unsloth + multi-GPU ─────────────────────────────────────────
    if (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
        and torch.distributed.get_world_size() > 1
        and args.use_unsloth
    ):
        raise NotImplementedError("Unsloth is not supported in distributed (multi-GPU) training.")

    # ── Quantization config ────────────────────────────────────────────────
    bnb_config         = None
    quant_storage_dtype = None

    if args.use_4bit_quantization:
        compute_dtype       = getattr(torch, args.bnb_4bit_compute_dtype)
        quant_storage_dtype = getattr(torch, args.bnb_4bit_quant_storage_dtype)

        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=args.bnb_4bit_quant_type,
            bnb_4bit_compute_dtype=compute_dtype,
            bnb_4bit_use_double_quant=args.use_nested_quant,
            bnb_4bit_quant_storage=quant_storage_dtype,
        )
        logger.info(f"4-bit quantization enabled — compute dtype: {args.bnb_4bit_compute_dtype}")

        if compute_dtype == torch.float16:
            major, _ = torch.cuda.get_device_capability()
            if major >= 8:
                logger.warning(
                    "Your GPU supports bfloat16. Consider passing --bf16 "
                    "for faster and more stable training."
                )

    # FIX: was incorrectly nested inside the 4-bit block — now a proper elif
    elif args.use_8bit_quantization:
        bnb_config = BitsAndBytesConfig(load_in_8bit=True)
        logger.info("8-bit quantization enabled.")

    # ── Load model ─────────────────────────────────────────────────────────
    if args.use_unsloth:
        model, _ = FastLanguageModel.from_pretrained(
            model_name=args.model_name_or_path,
            max_seq_length=data_args.max_seq_length,
            dtype=None,
            load_in_4bit=args.use_4bit_quantization,
        )
        logger.info(f"Loaded model via Unsloth: {args.model_name_or_path}")
    else:
        torch_dtype = (
            quant_storage_dtype
            if quant_storage_dtype and quant_storage_dtype.is_floating_point
            else torch.float32
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name_or_path,
            quantization_config=bnb_config,
            trust_remote_code=True,
            attn_implementation="flash_attention_2" if args.use_flash_attn else "eager",
            torch_dtype=torch_dtype,
        )
        logger.info(f"Loaded model: {args.model_name_or_path}")

    # ── LoRA / PEFT config ─────────────────────────────────────────────────
    peft_config = None
    if args.use_peft_lora and not args.use_unsloth:
        peft_config = LoraConfig(
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            r=args.lora_r,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=_parse_lora_modules(args.lora_target_modules),
        )
        logger.info(
            f"LoRA enabled — r={args.lora_r}, alpha={args.lora_alpha}, "
            f"dropout={args.lora_dropout}, targets={args.lora_target_modules}"
        )

    # ── Tokenizer & special tokens ─────────────────────────────────────────
    special_tokens = None
    chat_template  = None   # single declaration — FIX: removed duplicate

    if args.chat_template_format == "chatml":
        special_tokens = ChatmlSpecialTokens
        chat_template  = DEFAULT_CHATML_CHAT_TEMPLATE
    elif args.chat_template_format == "zephyr":
        special_tokens = ZephyrSpecialTokens
        chat_template  = DEFAULT_ZEPHYR_CHAT_TEMPLATE

    if special_tokens is not None:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            pad_token=special_tokens.pad_token.value,
            bos_token=special_tokens.bos_token.value,
            eos_token=special_tokens.eos_token.value,
            additional_special_tokens=special_tokens.list(),
            trust_remote_code=True,
        )
        tokenizer.chat_template = chat_template
        model.resize_token_embeddings(len(tokenizer), pad_to_multiple_of=8)
        logger.info(
            f"Tokenizer loaded with '{args.chat_template_format}' template. "
            f"Vocab size: {len(tokenizer)}"
        )
    else:
        tokenizer = AutoTokenizer.from_pretrained(
            args.model_name_or_path,
            trust_remote_code=True,
        )
        tokenizer.pad_token = tokenizer.eos_token
        logger.info("Tokenizer loaded — pad_token set to eos_token.")

    # ── Unsloth LoRA patching ──────────────────────────────────────────────
    if args.use_unsloth:
        model = FastLanguageModel.get_peft_model(
            model,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            r=args.lora_r,
            target_modules=_parse_lora_modules(args.lora_target_modules),
            use_gradient_checkpointing=training_args.gradient_checkpointing,
            random_state=training_args.seed,
            max_seq_length=data_args.max_seq_length,
        )
        logger.info("Unsloth LoRA patching applied.")

    return model, peft_config, tokenizer
