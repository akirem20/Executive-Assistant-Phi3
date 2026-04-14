import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig



class ExecutiveAssistant:
    def __init__(self, base_id, adapter_path):
        self.tokenizer = AutoTokenizer.from_pretrained(base_id)

        # Optimized quantization config
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type='nf4',
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True
        )

        # Load and merge
        base = AutoModelForCausalLM.from_pretrained(
            base_id,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=False
        )
        self.model = PeftModel.from_pretrained(base, adapter_path).eval()

    def generate(self, query):
        prompt = f"<|user|>\n{query}<|end|>\n<|assistant|>\n"
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)

        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=100,
                do_sample=True,
                temperature=0.7,
                eos_token_id=self.tokenizer.eos_token_id
            )

        return self.tokenizer.decode(outputs[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True)


# --- Usage ---
ai = ExecutiveAssistant("microsoft/Phi-3-mini-4k-instruct", "./train_executif")
print(ai.generate("Give me one tip for my ML study session."))