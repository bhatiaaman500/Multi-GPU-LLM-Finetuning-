# 🚀 Multi-GPU LLM Fine-Tuning

Fine-tune large language models (LLMs) efficiently using **LoRA / QLoRA** across **single or multiple GPUs** — without needing a data center.

Built with HuggingFace Transformers, PEFT, TRL, and BitsAndBytes.

---

## ✨ Features

- ✅ **LoRA & QLoRA** — train only a fraction of parameters
- ✅ **4-bit / 8-bit quantization** — run large models on limited GPU RAM
- ✅ **Multi-GPU support** — via PyTorch FSDP and DDP
- ✅ **Flash Attention 2** — faster attention on Ampere+ GPUs
- ✅ **Unsloth** — 2x faster single-GPU training
- ✅ **ChatML & Zephyr** chat templates built-in
- ✅ **Checkpoint resuming** — pick up training where you left off
- ✅ **HuggingFace Hub + local dataset** support

---

## 🗂️ Project Structure

```
Multi-GPU-LLM-Finetuning/
├── train.py            # Main training entry point
├── utils.py            # Model, tokenizer & dataset utilities
├── config.json         # Example training configuration
├── launch.sh           # Single & multi-GPU launch script
├── requirements.txt    # Python dependencies
└── README.md
```

---

## ⚙️ Installation

```bash
git clone https://github.com/YOUR_USERNAME/Multi-GPU-LLM-Finetuning.git
cd Multi-GPU-LLM-Finetuning

pip install -r requirements.txt
```

**Optional — Flash Attention 2** (requires Ampere+ GPU, CUDA ≥ 11.6):
```bash
pip install flash-attn --no-build-isolation
```

**Optional — Unsloth** (single GPU only, 2x faster):
```bash
pip install unsloth
```

---

## 🚀 Quick Start

### Single GPU
```bash
python train.py \
  --model_name_or_path "meta-llama/Llama-2-7b-hf" \
  --dataset_name "timdettmers/openassistant-guanaco" \
  --use_peft_lora \
  --use_4bit_quantization \
  --output_dir "./output" \
  --num_train_epochs 3 \
  --bf16
```

### Multi-GPU (4 GPUs)
```bash
torchrun --nproc_per_node=4 train.py \
  --model_name_or_path "meta-llama/Llama-2-7b-hf" \
  --dataset_name "timdettmers/openassistant-guanaco" \
  --use_peft_lora \
  --use_4bit_quantization \
  --output_dir "./output" \
  --num_train_epochs 3 \
  --bf16
```

### From JSON Config
```bash
python train.py config.json
```

### Using Launch Script
```bash
bash launch.sh single          # single GPU
bash launch.sh multi           # all available GPUs
bash launch.sh multi 2         # 2 GPUs
bash launch.sh config config.json
```

---

## 🔧 Key Arguments

### Model
| Argument | Default | Description |
|---|---|---|
| `--model_name_or_path` | required | HuggingFace model ID or local path |
| `--use_peft_lora` | False | Enable LoRA fine-tuning |
| `--lora_r` | 64 | LoRA rank (8-16 for most tasks) |
| `--lora_alpha` | 16 | LoRA scaling factor |
| `--use_4bit_quantization` | False | 4-bit QLoRA |
| `--use_8bit_quantization` | False | 8-bit quantization |
| `--use_flash_attn` | False | Flash Attention 2 |
| `--use_unsloth` | False | Unsloth (single GPU only) |
| `--chat_template_format` | none | `chatml` \| `zephyr` \| `none` |

### Data
| Argument | Default | Description |
|---|---|---|
| `--dataset_name` | guanaco | HuggingFace dataset or local path |
| `--max_seq_length` | 512 | Max token length |
| `--splits` | train,test | Dataset splits to load |
| `--packing` | False | Pack short sequences for efficiency |

---

## 🧠 How It Works

```
Your Dataset (Q&A pairs)
        ↓
  create_datasets()       ← load, format, split
        ↓
create_and_prepare_model() ← load model + quantize + LoRA
        ↓
     SFTTrainer           ← supervised fine-tuning
        ↓
  💾 Saved Fine-tuned Model
```

---

## 📊 Supported Models

Any HuggingFace CausalLM, including:

- LLaMA 2 / LLaMA 3
- Mistral 7B
- Zephyr
- Falcon
- Gemma
- Phi-2 / Phi-3

---

## 🗺️ Roadmap

- [ ] Inference script (`inference.py`)
- [ ] FastAPI serving endpoint
- [ ] RAG pipeline integration
- [ ] Gradio chat UI
- [ ] DeepSpeed ZeRO-3 config

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
