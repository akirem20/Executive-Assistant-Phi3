import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig
from datasets import load_dataset


class ExecutiveTrainer:
    def __init__(self, model_id):
        self.model_id = model_id

        # 1. Load Tokenizer with remote code support
        self.tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)

        # 2. Safety check for the EOS token (Fixes your None error)
        if self.tokenizer.eos_token is None:
            self.tokenizer.eos_token = '<|end|>'  # Phi-3 specifically uses <|end|>

        self.tokenizer.pad_token = self.tokenizer.eos_token

        # 3. Hardware Setup (Quantization)
        self.bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )

    def prepare_model(self):
        # 1. Load the base model
        # We use a local variable 'base_model' here to avoid shadowing
        base_model = AutoModelForCausalLM.from_pretrained(
            self.model_id,
            quantization_config=self.bnb_config,
            trust_remote_code=True
        )

        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            target_modules=["qkv_proj"],
            lora_dropout=0.05,
            task_type="CAUSAL_LM"
        )

        # 2. Assign the PEFT version to 'self.model'
        # Now it belongs to the class, not the global scope!
        self.model = get_peft_model(base_model, peft_config)
        return self.model

    def load_data(self, file_path):
        def format_chat(example):
            m = example["messages"]
            text = f"<|system|>\n{m[0]['content']}<|end|>\n<|user|>\n{m[1]['content']}<|end|>\n<|assistant|>\n{m[2]['content']}<|end|>"
            return {"text": text}

        ds = load_dataset("json", data_files=file_path, split="train")
        return ds.map(format_chat)

    def run_training(self, train_ds, model, output_dir="./train_executif"):
        # 3. Training Parameters
        config = SFTConfig(
            output_dir=output_dir,
            max_steps=40,
            learning_rate=2e-4,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=4,
            bf16=torch.cuda.is_bf16_supported(),  # Auto-check hardware
            logging_steps=5,
            dataset_text_field="text"
        )

        trainer = SFTTrainer(model=model, args=config, train_dataset=train_ds)
        trainer.train()
        model.save_pretrained(output_dir)


# --- EXECUTION ---
if __name__ == "__main__":
    et = ExecutiveTrainer("microsoft/Phi-3-mini-4k-instruct")

    print("Initializing Model & Data...")
    model = et.prepare_model()
    dataset = et.load_data("data.jsonl")

    print("Starting Training...")
    et.run_training(dataset, model)
    print("Training Complete. Adapter saved to ./train_executif")