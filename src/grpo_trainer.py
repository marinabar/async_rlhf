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

import sys
sys.path.append("/workspace-SR008.nfs2/users/barannikov/async_rlhf") 

from src.vllm_utils import patch_uniproc_executor_for_device
from src.online_dpo_trainer import OnlineDPOConfig
from src.tensor_utils import to_vllm_requests, format_trainer_input, compute_log_probs, create_completion_mask, get_top_samples, selective_log_softmax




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
    "default will put it on accelerate.num_processes + 1"
    vllm_gpu_memory_utilization: float = 0.9
    train_mode = "img"
    train_size = None


class GRPOVLLMTrainer(RLOOTrainer):
    def __init__(
        self,
        config: GRPOVLLMConfig,
        tokenizer: PreTrainedTokenizer,
        processor,
        policy: nn.Module,
        reward_fn,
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

        self.tokenizer = tokenizer
        self.processor = processor
        self.policy = policy

        self.policy.generation_config.eos_token_id = (
            None  # disable `pad_token_id` and `eos_token_id` because we just want to
        )
        self.policy.generation_config.pad_token_id = None  # generate tokens without truncation / padding
        self.reward_fn = reward_fn
        self.train_dataset = train_dataset
        self.train_dataset_len = len(train_dataset)
        self.data_collator = data_collator
        self.eval_dataset = eval_dataset
        self.optimizer, self.lr_scheduler = optimizers
        self.optimizer_cls_and_kwargs = None

        #########
        # calculate various batch sizes
        #########
        if args.total_episodes is None:  # allow the users to define episodes in terms of epochs.
            args.total_episodes = args.num_train_epochs * self.train_dataset_len
        accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps)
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
        # assert args.num_generations == 2, "currently only support 2"
        assert args.num_generations >= 2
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
            self.tokenizer,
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
            shuffle=True,
            drop_last=True,
            collate_fn=lambda b: b,
        )
        # sync random states for DataLoader(shuffle=True) before `accelerator.prepare`
        # see https://gist.github.com/vwxyzjn/2581bff1e48e185e0b85b6dfe1def79c
        torch.manual_seed(args.seed)
        self.model, self.optimizer, self.dataloader = accelerator.prepare(self.model, self.optimizer, self.dataloader)
        torch.manual_seed(self.local_seed)


    def train(self):
        args = self.args
        accelerator = self.accelerator
        optimizer = self.optimizer
        model = self.model
        self.model_wrapped = self.model
        reward_fn = self.reward_fn
        tokenizer = self.tokenizer
        dataloader = self.dataloader
        device = accelerator.device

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
                    ready
                ),
            )
            thread.start()
            ready.wait()

        if self.args.sync:
            next_trainer_inputs = None
        else:
            # send first batch of data to actor
            batch = next(iter_dataloader)                                   # list of raw samples
            requests, inputs, reward_meta, is_pc, is_img = to_vllm_requests(batch, self.processor)

            point_cloud_mm = [r["point_cloud"] for r in requests]

            next_trainer_inputs = format_trainer_input(inputs, point_cloud_mm, is_pc, is_img, device,
                                      num_generations=args.num_generations)

            # replicate requests for vllm engine
            reqs_k = [r for r in requests for _ in range(args.num_generations)]
            g_requests_list = gather_object(reqs_k)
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
                requests, inputs, reward_meta, is_pc, is_img = to_vllm_requests(batch, self.processor)
                point_cloud_mm = [r["point_cloud"] for r in requests]

                next_trainer_inputs = format_trainer_input(inputs, point_cloud_mm, is_pc, is_img, device,
                                        num_generations=args.num_generations)
                
                if self.args.sync:
                    trainer_inputs = next_trainer_inputs

                reqs_k = [r for r in requests for _ in range(args.num_generations)]
                g_requests_list = gather_object(reqs_k)
                # send new prompts for generation and receive output ids from llm
                if accelerator.is_main_process:
                    model_named_parameters = accelerator._get_named_parameters(model)
                    param_prompt_Q.put((model_named_parameters.items(), g_requests_list))
                    g_response_ids = response_ids_Q.get()

                    DUMMY_PAD_TOKEN = 0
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
                context_length = prompt_ids.shape[1]
                
                input_ids = torch.cat([prompt_ids, local_vllm_responses], dim=1)
                comp_mask  = create_completion_mask(local_vllm_responses, tokenizer.eos_token_id).to(device)  # [B, R]
                comp_mask  = comp_mask * (local_vllm_responses != 0).int()                  # drop DUMMY pads
                attn_mask  = torch.cat([(prompt_ids != tokenizer.pad_token_id).long(), comp_mask], dim=1)        # [B, Q+R]

                # decode trimmed completions for reward_fn
                trimmed = [seq[mask.bool()] for seq, mask in zip(local_vllm_responses, comp_mask)]
                decoded = [tokenizer.decode(t, skip_special_tokens=True) for t in trimmed]

                rewards = torch.tensor(self.reward_fn(decoded, None), device=device, dtype=torch.float32)

                sel_inputs, sel_adv, sel_resp = get_top_samples(
                    rewards, 
                    input_ids, attn_mask, comp_mask, trainer_inputs["point_clouds"], 
                    local_vllm_responses, trainer_inputs["is_pc"], trainer_inputs["is_img"], trainer_inputs["pixel_values_videos"], trainer_inputs["video_grid_thw"], 
                    args.num_generations, device, top_k=args.top_samples
                )

                keep_len  = sel_resp.size(1)
                logits_to_keep = keep_len
                # baseline log-probs (frozen this batch)
                with torch.no_grad():       
                        out = forward(
                            model,
                            input_ids=sel_inputs["input_ids"].clone(),
                            attention_mask=sel_inputs["attention_mask"].clone(),
                            point_clouds=sel_inputs["point_clouds"].clone(),
                            is_pc=sel_inputs["is_pc"].clone(),
                            is_img=sel_inputs["is_img"].clone(),
                            pixel_values_videos=sel_inputs["pixel_values_videos"].clone() if sel_inputs["pixel_values_videos"] is not None else None,
                            video_grid_thw=sel_inputs["video_grid_thw"].clone() if sel_inputs["video_grid_thw"] is not None else None,
                        )
                        input_ids = sel_inputs["input_ids"][:, -logits_to_keep:]
                        logits = out.logits
                        logits = logits[:, -logits_to_keep:, :]
                        token_log_probs = selective_log_softmax(logits, input_ids)              # per-seq


            del out, logits, tok_lp
            # ===== GRPO updates (with Accelerate accumulation) =====
            idx = torch.arange(sel_inputs["input_ids"].size(0), device=device)
            mini_batches = torch.split(idx, args.per_device_train_batch_size)

            avg_loss = 0.0
            for grpo_iter in range(self.args.batch_updates):
                t0 = time.perf_counter()
                optimizer.zero_grad()
                total_loss_in_iter = 0.0

                for mi in mini_batches:
                    with accelerator.accumulate(model):            
                        out = forward(
                            model,
                            input_ids=sel_inputs["input_ids"][mi].clone(),
                            attention_mask=sel_inputs["attention_mask"][mi].clone(),
                            point_clouds=sel_inputs["point_clouds"][mi].clone(),
                            is_pc=sel_inputs["is_pc"][mi].clone(),
                            is_img=sel_inputs["is_img"][mi].clone(),
                            pixel_values_videos=sel_inputs["pixel_values_videos"][mi].clone() if sel_inputs["pixel_values_videos"] is not None else None,
                            video_grid_thw=sel_inputs["video_grid_thw"][mi].clone() if sel_inputs["video_grid_thw"] is not None else None,
                        )
                        input_ids = sel_inputs["input_ids"][:, -logits_to_keep:]
                        logits = out.logits
                        logits = logits[:, -logits_to_keep:, :]
                        token_log_probs = selective_log_softmax(logits, input_ids)

                        ratio = torch.exp(token_log_probs - old_log_probs[mi])
                        surr1 = ratio * sel_adv[mi]
                        surr2 = torch.clamp(ratio, 1 - self.args.epsilon_low, 1 + self.args.epsilon_high) * sel_adv[mi]
                        per_token_loss = torch.min(surr1, surr2)


                        loss = -torch.clamp(torch.nan_to_num(((per_token_loss * sel_inputs["completion_mask"][mi]).sum(dim=1) / sel_inputs["completion_mask"][mi].sum(dim=1)), 0, 0,
                                                0), min=-10, max=10).mean()
                        

                        total_loss_in_iter += loss.item()

                        accelerator.backward(loss)
                    
                    del logits, token_log_probs, ratio, surr1, surr2, loss

                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.1)
                optimizer.step()
                wait = time.perf_counter() - t0

                avg_loss += total_loss_in_iter
                if accelerator.is_main_process:
                    accelerator.print(
                        f"GRPO Iter {grpo_iter+1}/{self.args.batch_updates}  Loss: {total_loss_in_iter:.4f}  "
                        f"AvgR: {rewards.mean().item():.4f}  GradNorm: {float(norm):.3f}  time: {wait:.2f}s"
                    )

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
    ready
    ):
    
    import sys
    sys.path.append("/workspace-SR008.nfs2/users/barannikov/async_rlhf")  # parent of cadrille_plugin
    import cadrille_plugin

    patch_uniproc_executor_for_device()

    generation_config = SamplingParams(
        temperature=(temperature + 1e-7),
        top_p=1.0,
        max_tokens=response_length,
        stop_token_ids=[],
        include_stop_str_in_output=True,
        logprobs=1
    )

    llm = LLM(
        model=model_name_or_path,
        tensor_parallel_size=1,
        device=vllm_device,
        dtype=vllm_dtype,
        gpu_memory_utilization=vllm_gpu_memory_utilization,
        #enforce_eager=True
    )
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
        """"
        prompts, mms = [], []
        for entry in g_requests_list:
            prompts.append(entry["prompt"])
            mms.append(entry.get("multi_modal_data"))
        """
        print(f"g_requests_list {g_requests_list}")
        outputs = llm.generate(g_requests_list, sampling_params=generation_config, use_tqdm=False)
        if i % logging_steps == 0:
            print(
                f"🏃🏃🏃 load and gen of {len(g_requests_list)} prompts took: {time.time() - vllm_start_time:.2f} seconds"
            )
        response_token_ids = []
        for output in outputs:
            response_token_ids.append(output.outputs[0].token_ids)

        response_ids_Q.put(response_token_ids)
