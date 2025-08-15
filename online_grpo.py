import multiprocessing
import os
from dataclasses import dataclass, field

import torch
from accelerate import PartialState
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoProcessor
)
from trl import ModelConfig
from trl.trainer.utils import get_peft_config

from src.grpo_trainer import GRPOVLLMConfig, GRPOVLLMTrainer
from utils_async_rewards import init_pool
from src.utils import TRLParser
from cadrille_plugin.cadrille import Cadrille
from cad_dataset import RealDatasetMM
import numpy as np

os.environ["NCCL_CUMEM_ENABLE"] = "0"
SEED = 16

@dataclass
class ScriptArguments:
    output_global_parent_dir: str = None
    "parent dir that output dir goes under"

    dataset_name: str = field(default=None, metadata={"help": "the dataset name"})
    dataset_train_split: str = field(default="train", metadata={"help": "the name of the training set of the dataset"})
    dataset_test_split: str = field(default="test", metadata={"help": "the name of the training set of the dataset"})
    train_mode: str = "img"
    train_size: int = None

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
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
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
    init_pool(8)
    policy = Cadrille.from_pretrained(
        config.sft_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2")

    ################
    # Dataset
    ################
    eval_data_deepcad = RealDatasetMM(path=f'/home/jovyan/users/zhemchuzhnikov/tarasov/data/deepcad_test', file_name='test.pkl', n_points=256, size=1000)
    train_data = RealDatasetMM(path=f'/home/jovyan/users/zhemchuzhnikov/tarasov/data/deepcad_fusion_train', file_name='train_small.pkl', n_points=256, mode=config.train_mode, noise_scale_pc=0.01, size=config.train_size)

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
        train_dataset=train_data,
        eval_dataset=None,
        reward_fn=reward_fn,
    )
    trainer.train()
    
    if True:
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
