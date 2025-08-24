import multiprocessing
import os
from dataclasses import dataclass, field


import numpy as np
from pathlib import Path
#import sys
#sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# --- force slow image processor everywhere, before vllm imports ---
import transformers
from transformers import AutoImageProcessor, AutoProcessor, Qwen2VLImageProcessor

""""
# 1) Force AutoImageProcessor to use slow
_orig_aip = AutoImageProcessor.from_pretrained
def _aip_force_slow(path, *args, **kwargs):
    kwargs["use_fast"] = False
    proc = _orig_aip(path, *args, **kwargs)
    # If a Fast instance still slipped through, rebuild as slow
    if proc.__class__.__name__ == "Qwen2VLImageProcessorFast":
        proc = Qwen2VLImageProcessor(**proc.to_dict())m
    return proc
AutoImageProcessor.from_pretrained = staticmethod(_aip_force_slow)

# 2) Ensure AutoProcessor also requests slow image processor
_orig_ap = AutoProcessor.from_pretrained
def _ap_force_slow(path, *args, **kwargs):
    kwargs.setdefault("use_fast", False)
    return _orig_ap(path, *args, **kwargs)
AutoProcessor.from_pretrained = _ap_force_slow"""



import torch
from torch.utils.data import ConcatDataset
from accelerate import PartialState
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    AutoProcessor,
    Qwen2VLForConditionalGeneration
)
from trl import ModelConfig
from trl.trainer.utils import get_peft_config

from utils_async_rewards import init_pool
from src_cadrecode.grpo_trainer_cad_recodev2 import GRPOVLLMConfig, GRPOVLLMTrainer
from src_cadrecode.stl_image_to_code_dataset import STLImageToCode
from src.utils import TRLParser

os.environ["NCCL_CUMEM_ENABLE"] = "0"
SEED = 16
STLS_ROOT   = Path("/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/train/stls_v2")

TRAIN_SPLIT = Path("/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/elistratovm/CADEvolve/clustering/train_list")
VAL_SPLIT   = Path("/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/elistratovm/CADEvolve/clustering/val_list")
IMAGE_SIZE  = 130 


def _get_patch_size(model) -> int:
    """Read patch size from model.config.vision_config; fallback=14."""
    for k in ("patch_size", "patch_size_image", "patch_embed_size"):
        try:
            v = getattr(model.config.vision_config, k)
            if v is not None:
                return int(v)
        except Exception:
            pass
    return 14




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
    global VISION_PATCH_MULTIPLE
    parser = TRLParser((ScriptArguments, GRPOVLLMConfig, ModelConfig))
    args, config, model_config = parser.parse_args_and_config()
    torch.manual_seed(config.seed)
    torch.cuda.manual_seed_all(config.seed)
    ################
    # Model & Tokenizer
    ################
    
    processor = AutoProcessor.from_pretrained(config.sft_model_path,
                                              padding_side="left",
                                              )
    try:
        ip = processor.image_processor
        ip.do_resize = False
        ip.do_center_crop = False
        ip.do_rescale = True
        ip.do_normalize = True
    except Exception:
        pass

    import sys, transformers

    print(f"image processor initialized ", processor.image_processor)

    
    tokenizer = processor.tokenizer

    torch_dtype = (
        model_config.torch_dtype
        if model_config.torch_dtype in ["auto", None]
        else getattr(torch, model_config.torch_dtype)
    )
    init_pool(8)
    policy = Qwen2VLForConditionalGeneration.from_pretrained(
        config.sft_model_path,
        torch_dtype=torch.bfloat16,
        attn_implementation="flash_attention_2")

    VISION_PATCH_MULTIPLE = _get_patch_size(policy)
    print(f"[init] Vision patch multiple set to {VISION_PATCH_MULTIPLE}")

    ################
    # Dataset
    ################

    train_full = STLImageToCode(STLS_ROOT, TRAIN_SPLIT, img_size=IMAGE_SIZE)
    #val_ds     = STLImageToCode(STLS_ROOT, VAL_SPLIT,   img_size=IMAGE_SIZE)

    """
    DP_TRAIN_SPLIT = []
    STLS_DP_ROOT = "/home/jovyan/users/zhemchuzhnikov/tarasov/data/deepcad_fusion_train"
    train_deepcad = STLImageToCode(STLS_DP_ROOT, split_file=None, pickle_file='train_small.pkl', img_size=IMAGE_SIZE)
    train_combined = ConcatDataset([train_full, train_deepcad])
    """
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
        train_dataset=train_full,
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
