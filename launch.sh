#!/bin/bash
# =============================================================================
# launch.sh — Training launcher for Multi-GPU LLM Fine-Tuning
# =============================================================================
# Usage:
#   Single GPU   :  bash launch.sh single
#   Multi-GPU    :  bash launch.sh multi   (uses all available GPUs)
#   Custom GPUs  :  bash launch.sh multi 2 (uses 2 GPUs)
#   From config  :  bash launch.sh config  config.json
# =============================================================================

MODE=${1:-"single"}
NUM_GPUS=${2:-$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l)}
CONFIG=${2:-"config.json"}

echo "============================================"
echo "  Multi-GPU LLM Fine-Tuning Launcher"
echo "  Mode     : $MODE"
echo "============================================"

case $MODE in

  single)
    echo "Launching single-GPU training..."
    python train.py \
      --model_name_or_path "meta-llama/Llama-2-7b-hf" \
      --dataset_name "timdettmers/openassistant-guanaco" \
      --use_peft_lora \
      --use_4bit_quantization \
      --lora_r 64 \
      --lora_alpha 16 \
      --output_dir "./output" \
      --num_train_epochs 3 \
      --per_device_train_batch_size 4 \
      --gradient_checkpointing \
      --bf16 \
      --eval_strategy "epoch" \
      --logging_steps 10
    ;;

  multi)
    echo "Launching multi-GPU training on $NUM_GPUS GPUs..."
    torchrun \
      --nproc_per_node=$NUM_GPUS \
      --master_port=29500 \
      train.py \
      --model_name_or_path "meta-llama/Llama-2-7b-hf" \
      --dataset_name "timdettmers/openassistant-guanaco" \
      --use_peft_lora \
      --use_4bit_quantization \
      --lora_r 64 \
      --lora_alpha 16 \
      --output_dir "./output" \
      --num_train_epochs 3 \
      --per_device_train_batch_size 4 \
      --gradient_checkpointing \
      --bf16 \
      --eval_strategy "epoch" \
      --logging_steps 10
    ;;

  config)
    echo "Launching training from config file: $CONFIG"
    python train.py "$CONFIG"
    ;;

  *)
    echo "Unknown mode: $MODE"
    echo "Usage: bash launch.sh [single|multi|config] [num_gpus|config_file]"
    exit 1
    ;;

esac
