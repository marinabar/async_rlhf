import gc
import math
import os
import queue
import threading
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union
import multiprocessing as mp

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from accelerate import Accelerator, DistributedDataParallelKwargs
from accelerate.utils import broadcast, gather_object
from datasets import Dataset
from peft import PeftModel
from torch.utils.data import DataLoader
from torch.distributed.elastic.multiprocessing.errors import record

from transformers import (
    AutoProcessor,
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

processor = AutoProcessor.from_pretrained('/workspace-SR008.nfs2/users/barannikov/cadrille/models/cadrille', padding='longest', use_fast=True)    
processor.tokenizer.padding_side = "left"

processor.image_processor.size.update({
    "shortest_edge": 3136,
    "longest_edge": 12845056,
})


os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
os.environ["NCCL_DEBUG"] = "INFO"

import signal, traceback, sys
def _on_term(sig, frame):
    print("\n[SIGTERM] received", flush=True)
    traceback.print_stack(frame)
    sys.stdout.flush(); sys.stderr.flush()
signal.signal(signal.SIGTERM, _on_term)




def patch_processor(processor=processor):
    from types import MethodType
    from transformers.models.qwen2_vl import Qwen2VLImageProcessor, Qwen2VLProcessor
    from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo

    orig_get_hf_processor = Qwen2VLProcessingInfo.get_hf_processor
    orig_get_image_processor = Qwen2VLProcessingInfo.get_image_processor

    def _patched_get_hf_processor(self, *, min_pixels=None, max_pixels=None) -> Qwen2VLProcessor:
        #processor_origin = orig_get_hf_processor(self, min_pixels=min_pixels, max_pixels=max_pixels)
        #processor_origin.image_processor = processor.image_processor
        return processor

    def _patched_get_image_processor(self, *, min_pixels=None, max_pixels=None):
        #proc = _patched_get_hf_processor(self, min_pixels=min_pixels, max_pixels=max_pixels)
        image_processor = processor.image_processor
        #assert isinstance(image_processor, Qwen2VLImageProcessor)
        return image_processor

    # Bind methods to the class (affects all instances)
    Qwen2VLProcessingInfo.get_hf_processor = _patched_get_hf_processor
    Qwen2VLProcessingInfo.get_image_processor= _patched_get_image_processor


patch_processor()

from vllm import LLM, SamplingParams

import sys
sys.path.append("/workspace-SR008.nfs2/users/barannikov/async_rlhf") 


from src.vllm_utils import patch_uniproc_executor_for_device
from src.online_dpo_trainer import OnlineDPOConfig
from src.tensor_utils import to_vllm_requests, format_trainer_input, compute_log_probs, create_completion_mask, get_top_samples, selective_log_softmax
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


def create_optimizer_and_scheduler(self, num_training_steps: int):
    from transformers import get_scheduler
    from torch.optim.lr_scheduler import LambdaLR
    optimizer = torch.optim.AdamW(self.policy.parameters(), lr=self.args.learning_rate)
    #scheduler = LambdaLR(optimizer, lr_lambda=lambda step: 1.0)
    warmup_steps = 1_000
    scheduler = get_scheduler(
        name="cosine",
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=num_training_steps,
    )
    return optimizer, scheduler

def identity_collate(batch):
    return batch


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
        self.tokenizer = tokenizer
        self.processor = processor
        self.policy = policy
        self.train_dataset = train_dataset
        train_dataset.mode = args.data_train_mode
        self.train_dataset_len = len(train_dataset)
        self.data_collator = data_collator
        self.eval_dataset = eval_dataset

        #########
        # calculate various batch sizes
        #########
        if args.total_episodes is None:  # allow the users to define episodes in terms of epochs.
            args.total_episodes = args.num_train_epochs * self.train_dataset_len
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True, static_graph=False)

        accelerator = Accelerator(gradient_accumulation_steps=args.gradient_accumulation_steps, mixed_precision=None, kwargs_handlers=[ddp_kwargs])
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
        
        self.model = policy
        self.optimizer, self.lr_scheduler = create_optimizer_and_scheduler(self, num_training_steps=self.num_batches)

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
        #DL_CTX = mp.get_context("spawn")
        self.dataloader = DataLoader(
            self.train_dataset,
            batch_size=self.local_dataloader_batch_size,
            num_workers = 2,
            drop_last=True,
            collate_fn=identity_collate,
            multiprocessing_context="spawn",
            persistent_workers=True,
            #pin_memory=True
        )
        # sync random states for DataLoader(shuffle=True) before `accelerator.prepare`
        # see https://gist.github.com/vwxyzjn/2581bff1e48e185e0b85b6dfe1def79c
        torch.manual_seed(args.seed)
        #accelerator.native_amp = False
        #accelerator.scaler = None
        self.model, self.optimizer, self.dataloader = accelerator.prepare(self.model, self.optimizer, self.dataloader, )
        torch.manual_seed(self.local_seed)

    @record
    def train(self):
        args = self.args
        accelerator = self.accelerator
        optimizer = self.optimizer
        model = self.model
        self.model_wrapped = self.model
        tokenizer = self.tokenizer
        processor = self.processor
        dataloader = self.dataloader
        device = accelerator.device
        reward_fn = get_reward_function(args.failure_reward,  iou_coef=args.iou_coef, cd_coef=args.cd_coef, auc_coef=args.auc_coef)

        #reward_fn = dumy_reward_fn

        from utils_async_rewards import init_pool  
        init_pool(8)  # NonDaemonPool uses the forkserver ctx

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

        optimize_model_memory(model.module)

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

        DUMMY_PAD_TOKEN = processor.tokenizer.pad_token_id
        if accelerator.is_main_process:
            if args.fp16:
                vllm_dtype = torch.float16
            elif args.bf16:
                vllm_dtype = torch.bfloat16
            else:
                vllm_dtype = torch.float32

            vllm_device = args.vllm_device or f"cuda:{accelerator.num_processes}"
            print(f"vllm_device : {vllm_device}")
            response_ids_Q = queue.Queue(maxsize=1)
            param_prompt_Q = queue.Queue(maxsize=1)

            # wait for vllm engine to have started
            ready = threading.Event()
            #bad_words_ids = [[i] for i in range(len(tokenizer), model.module.get_input_embeddings().weight.size(0))]
            bad_words_ids = [[model.module.config.video_token_id]]
            ###### ################ ################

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
                ),
            )
            thread.start()
            ready.wait()

        if self.args.sync:
            next_trainer_inputs = None
        else:
            # send first batch of data to actor
            batch = next(iter_dataloader)                                   # list of raw samples
            requests, inputs, next_reward_meta, is_pc, is_img, point_cloud_mm = to_vllm_requests(batch, processor)
            #print(f"reward meta batch 1 : {next_reward_meta}")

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
            reward_meta = next_reward_meta
            self.state.episode += args.batch_size
            self.lr_scheduler.step()

            vllm_responses = torch.zeros(
                (args.batch_size * args.num_generations, args.response_length),
                device=device, dtype=torch.long,
            )

            with torch.no_grad():
                requests, inputs, next_reward_meta, is_pc, is_img, point_cloud_mm = to_vllm_requests(batch, processor)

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
                #del vllm_responses


                # ===== GRPO rollouts =====
                prompt_ids = trainer_inputs["input_ids"]
                prompt_mask = trainer_inputs["attention_mask"]
                prompt_length = prompt_ids.size(1)
                completion_ids = local_vllm_responses
                
                input_ids = torch.cat([prompt_ids, local_vllm_responses], dim=1)

                comp_mask  = create_completion_mask(completion_ids, tokenizer.eos_token_id).to(device)
                comp_mask  = comp_mask * (completion_ids != DUMMY_PAD_TOKEN).int()

                attn_mask  = torch.cat([prompt_mask, comp_mask], dim=1)

                # decode trimmed completions for reward_fn
                formatted_completions = processor.batch_decode(
                    completion_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
                    
                repeated_answers = [a["mesh_path"] for a in reward_meta for _ in range(args.num_generations)]
                rewards = torch.tensor(reward_fn(completions=formatted_completions, answer=repeated_answers), device=device, dtype=torch.float32)
                print("Rewards", rewards, flush=True)

                sel_inputs, sel_adv, sel_resp = get_top_samples(
                    rewards, 
                    input_ids, attn_mask, comp_mask, trainer_inputs["point_clouds"], 
                    local_vllm_responses, trainer_inputs["is_pc"], trainer_inputs["is_img"], trainer_inputs["pixel_values_videos"], trainer_inputs["video_grid_thw"], 
                    args.num_generations, device, top_k=args.top_samples
                )

                logits_to_keep = comp_mask.shape[1]


                out = model(
                    input_ids=sel_inputs["input_ids"].clone(),
                    attention_mask=sel_inputs["attention_mask"].clone(),
                    point_clouds=sel_inputs["point_clouds"].clone(),
                    is_pc=sel_inputs["is_pc"].clone(),
                    is_img=sel_inputs["is_img"].clone(),
                    pixel_values_videos=sel_inputs["pixel_values_videos"].clone() if sel_inputs["pixel_values_videos"] is not None else None,
                    video_grid_thw=sel_inputs["video_grid_thw"].clone() if sel_inputs["video_grid_thw"] is not None else None,
                )
                input_ids = sel_inputs["input_ids"][:, -logits_to_keep:]
                logits = out.logits[:, :-1, :]
                logits = logits[:, -logits_to_keep:, :]
                
                old_log_probs = selective_log_softmax(logits, input_ids).detach()



            #del out, logits
            # ===== GRPO updates (with Accelerate accumulation) =====
            idx = torch.arange(sel_inputs["input_ids"].size(0), device=device)
            mini_batches = torch.split(idx, args.per_device_train_batch_size * args.top_samples)

            avg_loss = 0.0
            for grpo_iter in range(self.args.batch_updates):
                t0 = time.perf_counter()
                optimizer.zero_grad()
                total_loss_in_iter = 0.0

                for mi in mini_batches:
                    with accelerator.accumulate(model):            
                        out = model(
                            input_ids=sel_inputs["input_ids"][mi].clone(),
                            attention_mask=sel_inputs["attention_mask"][mi].clone(),
                            point_clouds=sel_inputs["point_clouds"][mi].clone(),
                            is_pc=sel_inputs["is_pc"][mi].clone(),
                            is_img=sel_inputs["is_img"][mi].clone(),
                            pixel_values_videos=sel_inputs["pixel_values_videos"][mi].clone() if sel_inputs["pixel_values_videos"] is not None else None,
                            video_grid_thw=sel_inputs["video_grid_thw"][mi].clone() if sel_inputs["video_grid_thw"] is not None else None,
                        )
                        input_ids = sel_inputs["input_ids"][mi, -logits_to_keep:]
                        logits = out.logits[:, :-1, :]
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
                    
                    #del logits, token_log_probs, ratio, surr1, surr2, loss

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
                print(f"self.global step {self.state.global_step}")
                self.control = self.callback_handler.on_step_end(args, self.state, self.control)

                if self.control.should_save:
                    accelerator.print(f"[save] global_step={self.state.global_step}, episode={self.state.episode}")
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
    bad_words_ids=None
    ):
    
    import sys
    sys.path.append("/workspace-SR008.nfs2/users/barannikov/async_rlhf")  # parent of cadrille_plugin
    import cadrille_plugin
    os.environ["CUDA_VISIBLE_DEVICES"] = "6"
    patch_uniproc_executor_for_device()

    generation_config = SamplingParams(
        temperature=temperature,
        top_p=1.0,
        max_tokens=response_length,
        stop_token_ids=[],
        include_stop_str_in_output=True,
        logprobs=1,
        top_k=50,
    )
    generation_config._bad_words_token_ids = bad_words_ids

    patch_processor()
    print(f"initializing VLLM generator")
    llm = LLM(
        model=model_name_or_path,
        tensor_parallel_size=1,
        device=vllm_device,
        dtype=vllm_dtype,
        gpu_memory_utilization=vllm_gpu_memory_utilization,
        limit_mm_per_prompt={'video': 1, 'image': 0},
        enforce_eager=True,
        #enable_prefix_caching=False,
        #disable_mm_preprocessor_cache=True,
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
        outputs = llm.generate(g_requests_list, sampling_params=generation_config, use_tqdm=False)
        if i % logging_steps == 0:
            print(
                f"🏃🏃🏃 load and gen of {len(g_requests_list)} prompts took: {time.time() - vllm_start_time:.2f} seconds"
            )
        response_token_ids = []
        for output in outputs:
            response_token_ids.append(output.outputs[0].token_ids)
        response_ids_Q.put(response_token_ids)
        gc.collect()
