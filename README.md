## Executive Assistant AI (Phi-3-mini)
A specialized AI assistant fine-tuned using QLoRA on the Microsoft Phi-3-mini-4k-instruct architecture.

## 🛠️ Technical Stack
Base Model: Phi-3-mini-4k-instruct (3.8B)

Optimization: 4-bit NormalFloat (NF4) Quantization via bitsandbytes

Fine-tuning: PEFT/LoRA (Rank 16, Alpha 32)

Frameworks: PyTorch, HuggingFace Transformers, TRL, PEFT

## 🚀 Project Overview
This project demonstrates a full Fine-tuning to Inference pipeline. It represents the transition from classical ML foundations to production-grade Generative AI engineering. It includes:

Modular Trainer (train_koffi.py): A class-based Python script for supervised fine-tuning (SFT). It automates quantization setup, LoRA configuration, and chat-template data mapping.

Inference Engine (runtest.py): An optimized script for loading 4-bit quantized base models merged with custom adapters for high-performance local execution.

## 📂 Repository Structure
train_koffi.py: The "Creator" script for model fine-tuning.

runtest.py: The "Runner" script for local model interaction.

train_executif/: Weights directory containing adapter_config.json and adapter_model.bin.

requirements.txt: Complete dependency list for environment replication.

.gitignore: Configured to exclude heavy binaries and private datasets.

## 📈 Roadmap & Evolution
This project follows the Zhang Roadmap for AI/ML Engineering:

Phase 1 (Complete): Classical ML Foundations (Regression, Trees, Statistics).

Phase 2 (Current): LLM Fine-tuning & Local Inference Orchestration.

Phase 3 (Next Sunday): MLOps - Shifting to FastAPI service orchestration and Docker containerization.

## ⚙️ How to Run
Install Dependencies: pip install -r requirements.txt

Train Model: python train_koffi.py

Test Model: python runtest.py

Developed as part of an ongoing AI Engineering Journey in Vancouver, BC.
