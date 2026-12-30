"""Fine-tuning a model with GRPO and LoRA, using Unsloth and TRL. Needs a GPU with about 80 GB of memory."""

from dataclasses import dataclass
from pathlib import Path

from rlop.datasets import load_split, upsample
from rlop.prompts import build_prompt
from rlop.rewards import REWARD_FUNCTIONS


@dataclass(frozen=True)
class TrainConfig:
    dataset: str
    output_dir: str
    num_train_epochs: int
    base_model: str = "unsloth/Qwen2.5-7B-Instruct"
    lora_rank: int = 128
    max_completion_length: int = 4096
    learning_rate: float = 1e-6
    lr_scheduler_type: str = "constant_with_warmup"
    warmup_ratio: float = 0.1
    max_grad_norm: float = 0.1
    batch_size: int = 8
    gradient_accumulation_steps: int = 8
    num_generations: int = 8
    gpu_memory_utilization: float = 0.7
    seed: int = 3407
    report_to: str = "none"

    @classmethod
    def from_yaml(cls, path: Path) -> "TrainConfig":
        import yaml

        return cls(**yaml.safe_load(Path(path).read_text(encoding="utf-8")))


def train(config: TrainConfig) -> None:
    # isort: off
    from unsloth import FastLanguageModel  # must be imported before trl and transformers
    from datasets import Dataset
    from transformers import AutoTokenizer
    from trl import GRPOConfig, GRPOTrainer
    # isort: on

    cases = upsample(load_split(Path(config.dataset), "train"), config.seed)
    prompts = [build_prompt(record) for record in cases["Input"]]
    dataset = Dataset.from_dict({"prompt": prompts, "answer": cases["Target"].tolist()})

    tokenizer = AutoTokenizer.from_pretrained(config.base_model)
    max_prompt_length = max(map(len, tokenizer.apply_chat_template(prompts, tokenize=True)))

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=config.base_model,
        max_seq_length=max_prompt_length + config.max_completion_length,
        load_in_4bit=False,
        fast_inference=True,
        max_lora_rank=config.lora_rank,
        gpu_memory_utilization=config.gpu_memory_utilization,
        float8_kv_cache=False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=config.lora_rank,
        lora_alpha=config.lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=config.seed,
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=REWARD_FUNCTIONS,
        train_dataset=dataset,
        args=GRPOConfig(
            output_dir=config.output_dir,
            use_vllm=True,
            learning_rate=config.learning_rate,
            adam_beta1=0.9,
            adam_beta2=0.99,
            warmup_ratio=config.warmup_ratio,
            lr_scheduler_type=config.lr_scheduler_type,
            optim="paged_adamw_8bit",
            beta=0,  # no KL penalty, as the rewards are verifiable
            per_device_train_batch_size=config.batch_size,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            num_generations=config.num_generations,
            max_prompt_length=max_prompt_length,
            max_completion_length=config.max_completion_length,
            num_train_epochs=config.num_train_epochs,
            max_grad_norm=config.max_grad_norm,
            save_strategy="epoch",
            logging_steps=1,
            seed=config.seed,
            report_to=config.report_to,
        ),
    )
    trainer.train()

    model.save_lora(f"{config.output_dir}/lora")
    model.save_pretrained_merged(f"{config.output_dir}/merged", tokenizer, save_method="merged_16bit")
