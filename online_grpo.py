import multiprocessing
import os
from dataclasses import dataclass, field
from typing import Optional

import torch
from accelerate import PartialState
from datasets import load_dataset
from peft import get_peft_model
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
)
from trl import ModelConfig
from trl.trainer.utils import get_peft_config

from src.grpo_trainer import GRPOVLLMConfig, GRPOVLLMTrainer
from src.utils import TRLParser

import numpy as np

os.environ["NCCL_CUMEM_ENABLE"] = "0"


@dataclass
class ScriptArguments:
    output_global_parent_dir: str = None
    "parent dir that output dir goes under"

    dataset_name: str = field(default=None, metadata={"help": "the dataset name"})
    dataset_train_split: str = field(default="train", metadata={"help": "the name of the training set of the dataset"})
    dataset_test_split: str = field(default="test", metadata={"help": "the name of the training set of the dataset"})
    max_length: int = field(default=512, metadata={"help": "The maximum sequence length for SFT Trainer"})

    wandb_run_id: str = None
    single: bool = field(default=False)


def prepare_dataset(dataset, tokenizer):
    """
    pre tokenize dataset
    """
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    def tokenize(batch):
        queries = batch["query"]
        # If the tokenizer exposes a chat template, use it
        if hasattr(tokenizer, "apply_chat_template"):
            texts = [
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": q}],
                    add_generation_prompt=True,  # puts the assistant prefix
                    tokenize=False,
                )
                for q in queries
            ]
        else:
            texts = queries

        enc = tokenizer(texts, padding=False)
        ids = enc["input_ids"]
        return {"input_ids": ids, "lengths": [len(x) for x in ids]}

    return dataset.map(
        tokenize,
        batched=True,
        remove_columns=dataset.column_names,
        num_proc=multiprocessing.cpu_count(),
    )

def reward_fn(completions, answers = None) -> list[float]:
    rewards = np.random.randint(0, 10, size=len(completions))
    return rewards


if __name__ == "__main__":
    parser = TRLParser((ScriptArguments, GRPOVLLMConfig, ModelConfig))
    args, config, model_config = parser.parse_args_and_config()
    print(f"Starting run with the configuration")

    ################
    # Model & Tokenizer
    ################
    
    processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct",
                                              min_pixels=256 * 28 * 28,
                                              max_pixels=1280 * 28 * 28,
                                              padding_side="left",
                                              )
    tokenizer = processor.tokenizer

    torch_dtype = (
        model_config.torch_dtype
        if model_config.torch_dtype in ["auto", None]
        else getattr(torch, model_config.torch_dtype)
    )
    # fp16 is mixed precision and only the inference models (reward and ref) can have fp16 dtype
    policy_dtype = torch_dtype if torch_dtype != torch.float16 else torch.float32
    policy = AutoModelForCausalLM.from_pretrained(config.sft_model_path, torch_dtype=policy_dtype)

    ################
    # Dataset
    ################
    raw_datasets = load_dataset(args.dataset_name, split={
            "train":      f"train[:2048]",
            "validation": f"{args.dataset_test_split}[:192]"
        }, download_mode="reuse_dataset_if_exists")
    
    
    if config.sanity_check:
        for key in raw_datasets:
            raw_datasets[key] = raw_datasets[key].select(range(2048))
        config.push_to_hub = False
        config.report_to = ""
        config.save_strategy = "no"
        config.save_generations = False
        config.num_sample_generations = 0
        config.logging_steps = 1
        # config.per_device_train_batch_size = 8
        # config.gradient_accumulation_steps = 8
        # nproc = PartialState().num_processes
        # config.total_episodes = 64 * nproc * 5

    train_dataset = raw_datasets[args.dataset_train_split]
    eval_dataset = raw_datasets[args.dataset_test_split]

    # filtering
    assert train_dataset[0]["input_ids"][-1] != tokenizer.eos_token_id, "The last token should not be an EOS token"

    ################
    # Training
    ################

    if config.vllm:
        TrainerCls = GRPOVLLMTrainer
    else:
        raise NotImplementedError

    trainer = TrainerCls(
        config=config,
        tokenizer=tokenizer,
        processor=processor,
        policy=policy,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        reward_fn=reward_fn,
    )
    trainer.train()

    if not config.sanity_check:
        trainer.save_model(config.output_dir)
        if config.push_to_hub:
            trainer.push_to_hub()
            if PartialState().is_main_process and model_config.use_peft:
                model = trainer.policy.merge_and_unload()
                model.push_to_hub(config.hub_model_id)

        if trainer.accelerator.is_main_process:
            try:
                os.remove("output_dir")
            except OSError:
                pass

            os.symlink(config.output_dir, "output_dir")
