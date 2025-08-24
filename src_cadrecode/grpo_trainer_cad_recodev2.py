import gc
import math
import os
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator
from accelerate.utils import broadcast, gather_object
from datasets import Dataset
from peft import PeftModel
from torch.utils.data import DataLoader
from transformers import (
    DataCollatorWithPadding,
    GenerationConfig,
    PreTrainedTokenizer,
    TrainerCallback,
    TrainerControl,
    TrainerState,
)

from transformers.integrations import get_reporting_integration_callbacks
from transformers.trainer import DEFAULT_CALLBACKS, DEFAULT_PROGRESS_CALLBACK
from transformers.trainer_callback import CallbackHandler, PrinterCallback
from trl.models.utils import unwrap_model_for_generation
from trl.trainer.rloo_trainer import RLOOTrainer
from trl.trainer.utils import (
    disable_dropout_in_model,
    exact_div,
    forward,
    generate,
    print_rich_table,
)

from vllm import LLM, SamplingParams
from vllm.config import DeviceConfig, VllmConfig

import types, traceback, sys


from vllm.multimodal import MultiModalKwargs
_orig_batch = MultiModalKwargs.batch
"""
def _batch_images_only(mm_list):
    # Let vLLM assemble other multimodal keys (if any)
    #print(mm_list)
    mm = _orig_batch(mm_list)
    #if pixel_values_videos in mm:
    if "pixel_values" in mm:
        v = mm["pixel_values"]; g = mm["image_grid_thw"]
        #print(f"MM-BATCH before: pixel_values={tuple(v.shape)}, image_grid_thw={tuple(g.shape)}")
        # Collect per-request tensors (assume all are images and grids exist)
        feats = [m["pixel_values"] for m in mm_list]
    grids = [m["image_grid_thw"] for m in mm_list]  
    t,h,w = grids[0][0].tolist()
    #print("grid:", t,h,w, "THW:", t*h*w)
    return mm


MultiModalKwargs.batch = staticmethod(_batch_images_only)

from vllm.worker.model_runner import ModelInputForGPUBuilder 
from help_mm_inputs_vllm import _patch_compute_multi_modal_input

ModelInputForGPUBuilder._compute_multi_modal_input = _patch_compute_multi_modal_input"""

from src.vllm_utils import patch_uniproc_executor_for_device
from src.online_dpo_trainer import OnlineDPOConfig
from data_utils import to_vllm_requests, format_trainer_input, get_top_samples
from src.tensor_utils import create_completion_mask, selective_log_softmax
from src.rewards import get_reward_function

def dumy_reward_fn(completions, answers = None) -> list[float]:
    rewards = np.random.randint(0, 10, size=len(completions))
    return rewards


def optimize_model_memory(model):
    """
    Optimizes the model to use less memory during training.

    Args:
        model: The language model to optimize.

    Returns:
        The optimized model.

    Explanation:
        1. Sets the model to training mode.
        2. Disables KV caching to save memory.
        3. Enables gradient checkpointing to trade computation for memory.
        4. Ensures that input embeddings require gradients:
           - Either uses the built-in method if available.
           - Or adds a forward hook to the input embeddings layer.
        5. Returns the optimized model ready for memory-efficient training.
    """
    model.train()
    model.config.use_cache = False

    # First ensure inputs will require gradients
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    else:
        def make_inputs_require_grad(module, input, output):
            output.requires_grad_(True)
        model.get_input_embeddings().register_forward_hook(make_inputs_require_grad)

    # Then enable gradient checkpointing
    model.gradient_checkpointing_enable()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    return model


@dataclass
class GRPOVLLMConfig(OnlineDPOConfig):    
    num_generations: int = 16
    epsilon_high: float = 0.2
    epsilon_low: float = 0.2
    top_samples: Optional[int] = 4
    
    temperature: float = 1.0
    response_length: int = 128

    batch_updates: int = 1
    sync: bool = False
    vllm: bool = False
    vllm_device: str = None
    vllm_gpu_memory_utilization: float = 0.9
    data_train_mode: str = "img"
    data_train_size: int = None
    output_dir: str = "outputs"

    iou_coef: float = 10
    cd_coef: float = 0
    auc_coef: float = 0
    failure_reward: float = -10

tokenizer_g = None

class GRPOVLLMTrainer(RLOOTrainer):
    def __init__(
        self,
        config: GRPOVLLMConfig,
        tokenizer: PreTrainedTokenizer,
        processor,
        policy: nn.Module,
        train_dataset: Dataset,
        data_collator= None,
        eval_dataset = None,
        # less commonly used
        optimizers: Tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LambdaLR] = (
            None,
            None,
        ),
        # compute_metrics: Optional[Callable[[EvalPrediction], Dict]] = None,
        # model_init: Optional[Callable[[torch.nn.Module], None]] = None,
        callbacks: Optional[List[TrainerCallback]] = None,
    ) -> None:
        self.args = config
        args = config
        self.processor = processor
        self.policy = policy

        self.policy.generation_config.eos_token_id = (
            None  # disable `pad_token_id` and `eos_token_id` because we just want to
        )
        self.policy.generation_config.pad_token_id = None  # generate tokens without truncation / padding
        self.train_dataset = train_dataset
        train_dataset.mode = args.data_train_mode
        self.train_dataset_len = len(train_dataset)
        self.data_collator = data_collator
        self.eval_dataset = eval_dataset
        self.optimizer, self.lr_scheduler = optimizers
        self.optimizer_cls_and_kwargs = None
        global tokenizer_g
        tokenizer_g = tokenizer

        #########
        # calculate various batch sizes
        #########
        if args.total_episodes is None:  # allow the users to define episodes in terms of epochs.
            args.total_episodes = args.num_train_epochs * self.train_dataset_len
        accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, mixed_precision=None)
        self.accelerator = accelerator
        args.world_size = accelerator.num_processes
        args.local_batch_size = (
            args.per_device_train_batch_size * args.gradient_accumulation_steps * args.num_mini_batches
        )
        args.micro_batch_size = int(args.per_device_train_batch_size * args.world_size)
        args.batch_size = int(args.local_batch_size * args.world_size)
        args.mini_batch_size = exact_div(
            args.batch_size,
            args.num_mini_batches,
            "`batch_size` must be a multiple of `num_mini_batches`",
        )
        args.local_mini_batch_size = exact_div(
            args.local_batch_size,
            args.num_mini_batches,
            "`local_batch_size` must be a multiple of `num_mini_batches`",
        )
        if args.whiten_rewards:
            assert (
                args.local_mini_batch_size >= 8
            ), f"Per-rank minibatch size {args.local_mini_batch_size} is insufficient for whitening"
        # `per_rank_rollout_batch_size` is our `args.local_batch_size`
        # `per_rank_minibatch_size` is our `args.local_mini_batch_size`
        self.num_batches = int(args.total_episodes // args.batch_size)
        args.num_updates = self.num_batches * args.num_mini_batches * args.num_ppo_epochs
        self.local_seed = args.seed + accelerator.process_index * 100003  # Prime

        args.num_generations = config.num_generations
        self.processing_class = tokenizer
        print("tokenizer length:", len(tokenizer))
        self.local_dataloader_batch_size = args.local_batch_size


        #########
        # setup model, optimizer, and others
        #########
        """"
        for module in [policy]:
            disable_dropout_in_model(module)"""
        self.model = policy
        self.create_optimizer_and_scheduler(num_training_steps=self.num_batches)

        #########
        ### trainer specifics
        #########
        self.state = TrainerState(
            is_local_process_zero=self.is_local_process_zero(),
            is_world_process_zero=self.is_world_process_zero(),
        )

        default_callbacks = DEFAULT_CALLBACKS + get_reporting_integration_callbacks(self.args.report_to)
        callbacks = default_callbacks if callbacks is None else default_callbacks + callbacks
        self.callback_handler = CallbackHandler(
            callbacks,
            self.model,
            self.processing_class,
            self.optimizer,
            self.lr_scheduler,
        )
        self.add_callback(PrinterCallback if self.args.disable_tqdm else DEFAULT_PROGRESS_CALLBACK)
        self.control = TrainerControl()

        self.current_flos = 0
        self.hp_search_backend = None
        self.is_deepspeed_enabled = False
        self.is_fsdp_enabled = False
        # Create distant repo and output directory if needed
        self.hub_model_id = None
        if self.args.push_to_hub:
            self.init_hf_repo()
        if self.args.should_save:
            os.makedirs(self.args.output_dir, exist_ok=True)

        #########
        ### setup dataloader
        #########
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.local_dataloader_batch_size,
            num_workers = 20,
            pin_memory=True,
            shuffle=True,
            drop_last=True,
            collate_fn=lambda b: b,
        )
        # sync random states for DataLoader(shuffle=True) before `accelerator.prepare`
        # see https://gist.github.com/vwxyzjn/2581bff1e48e185e0b85b6dfe1def79c
        torch.manual_seed(args.seed)
        #accelerator.native_amp = False
        #accelerator.scaler = None
        self.model, self.optimizer, self.dataloader = accelerator.prepare(self.model, self.optimizer, self.dataloader, )
        torch.manual_seed(self.local_seed)


    def train(self):
        args = self.args
        accelerator = self.accelerator
        optimizer = self.optimizer
        processor = self.processor
        model = self.model
        self.model_wrapped = self.model

        DUMMY_PAD_TOKEN = processor.tokenizer.pad_token_id
        dataloader = self.dataloader
        device = accelerator.device
        reward_fn = get_reward_function(args.failure_reward,  iou_coef=args.iou_coef, cd_coef=args.cd_coef, auc_coef=args.auc_coef, var_name="result")

        #reward_fn = dumy_reward_fn

        def repeat_generator():
            while True:
                yield from dataloader

        iter_dataloader = iter(repeat_generator())
        accelerator.print("===training policy===")
        self.state.global_step = 0
        self.state.episode = 0
        start_time = time.time()
        stats_shape = (args.num_ppo_epochs, args.num_mini_batches, args.gradient_accumulation_steps)
        loss_stats = torch.zeros(stats_shape, device=device)

        optimize_model_memory(accelerator.unwrap_model(model))

        model.train()
        self.state.max_steps = args.num_updates
        self.state.num_train_epochs = args.total_episodes / self.train_dataset_len
        self.state.is_local_process_zero = self.is_local_process_zero()
        self.state.is_world_process_zero = self.is_world_process_zero()

        # Compute absolute values for logging, eval, and save if given as ratio
        if args.logging_steps is not None:
            if args.logging_steps < 1:
                self.state.logging_steps = math.ceil(self.state.max_steps * args.logging_steps)
            else:
                self.state.logging_steps = args.logging_steps
        if args.eval_steps is not None:
            if args.eval_steps < 1:
                self.state.eval_steps = math.ceil(self.state.max_steps * args.eval_steps)
            else:
                self.state.eval_steps = args.eval_steps
        if args.save_steps is not None:
            if args.save_steps < 1:
                self.state.save_steps = math.ceil(self.state.max_steps * args.save_steps)
            else:
                self.state.save_steps = args.save_steps

        if accelerator.is_main_process:
            if args.fp16:
                vllm_dtype = torch.float16
            elif args.bf16:
                vllm_dtype = torch.bfloat16
            else:
                vllm_dtype = torch.float32

            vllm_device = args.vllm_device or f"cuda:{accelerator.num_processes}"
            response_ids_Q = queue.Queue(maxsize=1)
            param_prompt_Q = queue.Queue(maxsize=1)

            # wait for vllm engine to have started
            ready = threading.Event()
            bad_words_ids = [[model.config.image_token_id]]

            from types import MethodType
            from transformers.models.qwen2_vl import Qwen2VLImageProcessorFast, Qwen2VLProcessor
            from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
            def _patched_get_hf_processor(self, *, min_pixels=None, max_pixels=None) -> Qwen2VLProcessor:
                return processor

            def _patched_get_image_processor(self, *, min_pixels=None, max_pixels=None):
                proc = _patched_get_hf_processor(self, min_pixels=min_pixels, max_pixels=max_pixels)
                image_processor = proc.image_processor
                assert isinstance(image_processor, Qwen2VLImageProcessorFast)
                return image_processor

            # Bind methods to the class (affects all instances)
            Qwen2VLProcessingInfo.get_hf_processor   = MethodType(_patched_get_hf_processor, Qwen2VLProcessingInfo)
            Qwen2VLProcessingInfo.get_image_processor= MethodType(_patched_get_image_processor, Qwen2VLProcessingInfo)
            print("Image processor : ", processor.image_processor)

            print("Accelerator device:", device)
            thread = threading.Thread(
                target=vllm_generate,
                args=(
                    args.sft_model_path,
                    vllm_device,
                    args.vllm_gpu_memory_utilization,
                    vllm_dtype,
                    response_ids_Q,
                    param_prompt_Q,
                    self.state.logging_steps,
                    args.temperature,
                    args.response_length,
                    ready,
                    bad_words_ids,
                    args.num_generations
                ),
            )
            thread.start()
            ready.wait()
        accelerator.wait_for_everyone()

        if self.args.sync:
            next_trainer_inputs = None
        else:
            # send first batch of data to actor
            batch = next(iter_dataloader)                                   # list of raw samples
            requests, inputs, reward_meta = to_vllm_requests(batch, processor)

            next_trainer_inputs = format_trainer_input(
                inputs, device, num_generations=args.num_generations
            )

            #reqs_k = build_k_requests(requests, args.num_generations)
            g_requests_list = gather_object(requests)
            if accelerator.is_main_process:
                param_prompt_Q.put((None, g_requests_list))

        self.control = self.callback_handler.on_train_begin(args, self.state, self.control)
        
        for batch_num in range(1, self.num_batches + 1):
            batch = next(iter_dataloader)
            trainer_inputs = next_trainer_inputs
            self.state.episode += args.batch_size
            self.lr_scheduler.step()

            vllm_responses = torch.zeros(
                (args.batch_size * args.num_generations, args.response_length),
                device=device, dtype=torch.long,
            )

            with torch.no_grad():
                requests, inputs, reward_meta = to_vllm_requests(batch, processor)

                next_trainer_inputs = format_trainer_input(
                    inputs, device, num_generations=args.num_generations
                )
                
                if self.args.sync:
                    trainer_inputs = next_trainer_inputs

                #reqs_k = build_k_requests(requests, args.num_generations)
                g_requests_list = gather_object(requests)
                # send new prompts for generation and receive output ids from llm
                if accelerator.is_main_process:
                    model_named_parameters = accelerator._get_named_parameters(model)
                    param_prompt_Q.put((model_named_parameters.items(), g_requests_list))
                    g_response_ids = response_ids_Q.get()

                    g_padded_response_ids = [
                        list(r) + [DUMMY_PAD_TOKEN] * (args.response_length - len(r)) for r in g_response_ids
                    ]
                    vllm_responses[:] = torch.tensor(g_padded_response_ids, device=device)

                batch_start_time = time.time()
                broadcast(vllm_responses, 0)
                local_vllm_responses = vllm_responses[
                    accelerator.local_process_index * trainer_inputs["input_ids"].shape[0] :
                    (accelerator.local_process_index + 1) * trainer_inputs["input_ids"].shape[0]
                ]

                # ===== GRPO rollouts =====
                prompt_ids = trainer_inputs["input_ids"]
                prompt_mask = trainer_inputs["attention_mask"]
                prompt_length = prompt_ids.size(1)
                completion_ids = local_vllm_responses
                
                input_ids = torch.cat([prompt_ids, local_vllm_responses], dim=1)

                comp_mask  = create_completion_mask(completion_ids, processor.tokenizer.eos_token_id).to(device)
                comp_mask  = comp_mask * (completion_ids != DUMMY_PAD_TOKEN).int()

                attn_mask  = torch.cat([prompt_mask, comp_mask], dim=1)

                # decode trimmed completions for reward_fn
                formatted_completions = processor.batch_decode(
                    completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                repeated_answers = [a["mesh_path"] for a in reward_meta for _ in range(args.num_generations)]
                #print(f"repeated_answers {repeated_answers}")
                #print(f"formatted_completions {formatted_completions}")
                rewards = torch.tensor(reward_fn(completions=formatted_completions, answer=repeated_answers), device=device, dtype=torch.float32)

                sel_inputs, sel_adv, sel_resp = get_top_samples(
                    rewards,
                    input_ids,
                    attn_mask,
                    comp_mask,
                    trainer_inputs.get("pixel_values"),
                    trainer_inputs.get("image_grid_thw"),
                    local_vllm_responses,
                    args.num_generations,
                    device,
                    top_k=args.top_samples,
                )

                logits_to_keep = comp_mask.shape[1]


                out = model(
                    input_ids=sel_inputs["input_ids"].clone(),
                    attention_mask=sel_inputs["attention_mask"].clone(),
                    pixel_values=sel_inputs["pixel_values"].clone() if sel_inputs.get("pixel_values") is not None else None,
                    image_grid_thw=sel_inputs["image_grid_thw"].clone() if sel_inputs.get("image_grid_thw") is not None else None,
                )
                input_ids = sel_inputs["input_ids"][:, -logits_to_keep:]
                logits = out.logits
                logits = logits[:, -logits_to_keep:, :]
                
                old_log_probs = selective_log_softmax(logits, input_ids).detach()



            del out, logits
            # ===== GRPO updates (with Accelerate accumulation) =====

            avg_loss = 0.0
            for grpo_iter in range(self.args.batch_updates):
                t0 = time.perf_counter()
                optimizer.zero_grad()
                total_loss_in_iter = 0.0

                with accelerator.accumulate(model):            
                    out = model(
                        input_ids=sel_inputs["input_ids"].clone(),
                        attention_mask=sel_inputs["attention_mask"].clone(),
                        pixel_values=sel_inputs["pixel_values"].clone() if sel_inputs.get("pixel_values") is not None else None,
                        image_grid_thw=sel_inputs["image_grid_thw"].clone() if sel_inputs.get("image_grid_thw") is not None else None,
                    )
                    input_ids = sel_inputs["input_ids"][:, -logits_to_keep:]
                    logits = out.logits
                    logits = logits[:, -logits_to_keep:, :]
                    token_log_probs = selective_log_softmax(logits, input_ids)

                    ratio = torch.exp(token_log_probs - old_log_probs)
                    surr1 = ratio * sel_adv
                    surr2 = torch.clamp(ratio, 1 - self.args.epsilon_low, 1 + self.args.epsilon_high) * sel_adv
                    per_token_loss = torch.min(surr1, surr2)


                    loss = -torch.clamp(torch.nan_to_num(((per_token_loss * sel_inputs["completion_mask"]).sum(dim=1) / sel_inputs["completion_mask"].sum(dim=1)), 0, 0,
                                            0), min=-10, max=10).mean()
                    

                    total_loss_in_iter += loss.item()

                    accelerator.backward(loss)
                    
                del logits, token_log_probs, ratio, surr1, surr2, loss

                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
                optimizer.step()
                wait = time.perf_counter() - t0

                avg_loss += total_loss_in_iter
                if accelerator.is_main_process:
                    logs = {
                        "loss": float(total_loss_in_iter),
                        "grpo/avg_reward": float(rewards.mean().item()),
                        "grad_norm": float(norm),
                        "time/wait": float(wait),
                        "grpo/iter": grpo_iter + 1,
                    }
                self.log(logs)
                self.state.global_step += 1
                self.control = self.callback_handler.on_step_end(args, self.state, self.control)

                if self.control.should_save:
                    self._save_checkpoint(model, trial=None, metrics=None)
                    self.control = self.callback_handler.on_save(self.args, self.state, self.control)

            # optional simple metrics
            if accelerator.is_main_process:
                self.log({
                    "grpo/avg_reward": rewards.mean().item(),
                    "grpo/loss_avg":   avg_loss / max(1, self.args.batch_updates),
                    "lr":              self.lr_scheduler.get_last_lr()[0],
                    "episode":         self.state.episode,
                })

            torch.cuda.empty_cache()
            gc.collect()

            total_time = time.time() - batch_start_time
            if batch_num % self.state.logging_steps == 0:
                accelerator.print(f"🙆 total batch time {total_time:.2f}s")

        if accelerator.is_main_process:
            param_prompt_Q.put((None, None))
            thread.join()

        self.control = self.callback_handler.on_train_end(args, self.state, self.control)
        if self.control.should_save:
            self._save_checkpoint(model, trial=None, metrics=None)
            self.control = self.callback_handler.on_save(self.args, self.state, self.control)


def vllm_generate(
    model_name_or_path: str,
    vllm_device: str,
    vllm_gpu_memory_utilization: float,
    vllm_dtype: str,
    response_ids_Q: queue.Queue,
    param_prompt_Q: queue.Queue,
    logging_steps: int,
    temperature: float,
    response_length: int,
    ready,
    bad_words_ids=None,
    stop_token_ids=[],
    num_generations=1,
    ):
    from unittest.mock import patch
    import contextlib

    #os.environ['CUDA_VISIBLE_DEVICES'] = 1 # your target device id, here cuda:1

    #

    #patch_uniproc_executor_for_device()
    """"
    device_cfg = DeviceConfig(device="cuda")

    vllm_cfg = VllmConfig(device_config=device_cfg, model=model_name_or_path,
        dtype=vllm_dtype,
        gpu_memory_utilization=vllm_gpu_memory_utilization,
        limit_mm_per_prompt={"image": 8, "video": 0},
        mm_processor_kwargs = processor_args,
        enforce_eager=True,)
    """

    #torch.cuda.set_device(1)
    #with patch("torch.distributed.get_world_size", return_value=1):
    with contextlib.nullcontext():
        generation_config = SamplingParams(
            n=num_generations,
            temperature=(temperature + 1e-7),
            top_p=1.0,
            max_tokens=700,
        )
        generation_config._bad_words_token_ids = bad_words_ids
        processor_args = {
                "data_format": "channels_first",
                "do_convert_rgb": True,
                "do_normalize": True,
                "do_rescale": True,
                "do_resize": False,
                "image_std": [
                    0.26862954,
                    0.26130258,
                    0.27577711
                ],
                "max_pixels": 12845056,
                "merge_size": 2,
                "min_pixels": 3136,
                "patch_size": 14,
                "resample": 3,
                "rescale_factor": 0.00392156862745098,
                "temporal_patch_size": 2}

        llm = LLM(
            model=model_name_or_path,
            tensor_parallel_size=1,
            #device=vllm_device,
            gpu_memory_utilization=vllm_gpu_memory_utilization,
            limit_mm_per_prompt={"image": 1, "video": 0},
            mm_processor_kwargs = processor_args,
            enforce_eager=True,
            enable_chunked_prefill=False
        )
        llm.llm_engine.tokenizer.padding_side = "right"
        print(f"🔥🔥🔥 vllm loaded in {vllm_dtype}")
        ready.set()
        llmp = llm.llm_engine.model_executor.driver_worker.model_runner.model

        i = 0
        while True:
            i += 1
            model_named_parameters, g_requests_list = param_prompt_Q.get()
            # print("got queries==================")
            if model_named_parameters is None and g_requests_list is None:
                print("model params and queries are None, exiting")
                break

            vllm_start_time = time.time()
            if i > 2:
                # print("🔥🔥🔥 Loading weights using shared memory;" "we expect the generations to be completely different")
                llmp.load_weights(model_named_parameters)
                print(f"load weights took: {time.time() - vllm_start_time:.2f} seconds")

            #print(f"g_requests_list {g_requests_list}")     
            for j, req in enumerate(g_requests_list):
                if "image" not in req["multi_modal_data"]:
                    print(f"🚨 Missing image at {j}")
            outputs = llm.generate(g_requests_list, sampling_params=generation_config, use_tqdm=False)
            if i % logging_steps == 0:
                print(
                    f"🏃🏃🏃 load and gen of {len(g_requests_list)} prompts took: {time.time() - vllm_start_time:.2f} seconds"
                )
            response_token_ids = []
            for output in outputs:
                for generation in output.outputs:
                    response_token_ids.append(generation.token_ids)



            response_ids_Q.put(response_token_ids)
                                