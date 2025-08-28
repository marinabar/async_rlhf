from dataclasses import dataclass, field
import os

"""
from transformers import AutoImageProcessor, AutoProcessor, Qwen2VLImageProcessor
# 1) Force AutoImageProcessor to use slow
_orig_aip = AutoImageProcessor.from_pretrained
def _aip_force_slow(path, *args, **kwargs):
    kwargs["use_fast"] = False
    proc = _orig_aip(path, *args, **kwargs)
    # If a Fast instance still slipped through, rebuild as slow
    if proc.__class__.__name__ == "Qwen2VLImageProcessorFast":
        proc = Qwen2VLImageProcessor(**proc.to_dict())
    return proc
AutoImageProcessor.from_pretrained = staticmethod(_aip_force_slow)

# 2) Ensure AutoProcessor also requests slow image processor
_orig_ap = AutoProcessor.from_pretrained
def _ap_force_slow(path, *args, **kwargs):
    kwargs.setdefault("use_fast", False)
    return _orig_ap(path, *args, **kwargs)
AutoProcessor.from_pretrained = _ap_force_slow"""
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


if __name__ == "__main__":
    import multiprocessing as mp
    from utils_async_rewards import close_pool
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    try:

        #mp.set_start_method("spawn", force=True)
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
        from src.utils import TRLParser
        from cadrille_plugin.cadrille import Cadrille
        from cad_dataset import RealDatasetMM
        import numpy as np

        os.environ["NCCL_CUMEM_ENABLE"] = "0"

        parser = TRLParser((ScriptArguments, GRPOVLLMConfig, ModelConfig))
        args, config, model_config = parser.parse_args_and_config()
        torch.manual_seed(config.seed)
        torch.cuda.manual_seed_all(config.seed)
        ################
        # Model & Tokenizer
        ################
        processor = AutoProcessor.from_pretrained(config.sft_model_path, padding='longest')    
        processor.tokenizer.padding_side = "left"

        processor.image_processor.size.update({
            "shortest_edge": 3136,
            "longest_edge": 12845056,
        })

        tokenizer = processor.tokenizer

        torch_dtype = (
            model_config.torch_dtype
            if model_config.torch_dtype in ["auto", None]
            else getattr(torch, model_config.torch_dtype)
        )
        
        policy = Cadrille.from_pretrained(
            config.sft_model_path,
            torch_dtype=torch.bfloat16,
            attn_implementation="flash_attention_2")

        ################
        # Dataset
        ################
        eval_data_deepcad = RealDatasetMM(path=f'/home/jovyan/users/zhemchuzhnikov/tarasov/data/deepcad_test', file_name='test.pkl', n_points=256, size=1000)
        train_data = RealDatasetMM(path=f'/home/jovyan/users/zhemchuzhnikov/tarasov/data/deepcad_fusion_train', file_name='train_small.pkl', n_points=256, mode=config.data_train_mode, noise_scale_pc=0.01, size=config.data_train_size)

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

    finally:
        close_pool()