"""Qwen model loading and deterministic language grounding."""

import time


class QwenModel:
    def __init__(self, args):
        import torch
        from transformers import (
            AutoProcessor,
            BitsAndBytesConfig,
            Qwen3VLForConditionalGeneration,
        )

        self.args, self.torch = args, torch
        self.records = []
        self.stage, self.obj, self.region = "perception_model_load", None, None
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in the Qwen/SAM environment")
        free, _ = torch.cuda.mem_get_info()
        minimum = 10 if args.quantization == "nf4" else 21
        if free < minimum * 1024**3:
            raise RuntimeError(
                f"Qwen {args.quantization} requires >= {minimum} GiB free; available {free / 1024**3:.2f}"
            )
        torch.set_num_threads(8)
        torch.manual_seed(0)
        torch.cuda.set_per_process_memory_fraction(0.90)
        torch.cuda.reset_peak_memory_stats()
        options = {}
        if args.quantization == "nf4":
            options["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                llm_int8_skip_modules=["visual", "lm_head"],
            )
        started = time.perf_counter()
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model,
            dtype=torch.bfloat16,
            device_map={"": "cuda:0"},
            attn_implementation="sdpa",
            local_files_only=True,
            **options,
        ).eval()
        self.processor = AutoProcessor.from_pretrained(
            args.model, local_files_only=True, min_pixels=262144, max_pixels=1048576
        )
        self.load_seconds = time.perf_counter() - started

    def query(self, image, prompt, tokens=256):
        inputs = self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": image},
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        ).to("cuda")
        self.torch.cuda.synchronize()
        started = time.perf_counter()
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs, do_sample=False, max_new_tokens=tokens
            )
        self.torch.cuda.synchronize()
        raw = self.processor.decode(
            output[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )
        return raw, {
            "seconds": time.perf_counter() - started,
            "peak_allocated_bytes": self.torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": self.torch.cuda.max_memory_reserved(),
        }
