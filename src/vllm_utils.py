from typing import List, Optional
import os

import torch
import vllm
import vllm.executor.uniproc_executor as ue
from vllm.worker.worker_base import WorkerWrapperBase
from vllm.utils import get_distributed_init_method, get_ip, get_open_port

from typing import List, Optional

import torch
import vllm
from vllm.distributed.parallel_state import (
    GroupCoordinator)
from vllm.executor.uniproc_executor import UniProcExecutor

import vllm.distributed.parallel_state as ps


def custom_initialize_model_parallel(
    tensor_model_parallel_size: int = 1,
    pipeline_model_parallel_size: int = 1,
    backend: Optional[str] = None,
) -> None:
    """
    Initialize model parallel groups.
    Arguments:
        tensor_model_parallel_size: number of GPUs used for tensor model
            parallelism.
        pipeline_model_parallel_size: number of GPUs used for pipeline model
            parallelism.
    Let's say we have a total of 8 GPUs denoted by g0 ... g7 and we
    use 2 GPUs to parallelize the model tensor, and 4 GPUs to parallelize
    the model pipeline. The present function will
    create 4 tensor model-parallel groups and 2 pipeline model-parallel groups:
        4 tensor model-parallel groups:
            [g0, g1], [g2, g3], [g4, g5], [g6, g7]
        2 pipeline model-parallel groups:
            [g0, g2, g4, g6], [g1, g3, g5, g7]
    Note that for efficiency, the caller should make sure adjacent ranks
    are on the same DGX box. For example if we are using 2 DGX-1 boxes
    with a total of 16 GPUs, rank 0 to 7 belong to the first box and
    ranks 8 to 15 belong to the second box.
    """
    # Get world size and rank. Ensure some consistencies.
    assert torch.distributed.is_initialized()
    world_size: int = torch.distributed.get_world_size()
    world_size: int = 1  # SingleGPULLM logic: only use a single GPUbackend = backend or torch.distributed.get_backend(
    backend = backend or torch.distributed.get_backend(
        ps.get_world_group().device_group)

    if (world_size
            != tensor_model_parallel_size * pipeline_model_parallel_size):
        raise RuntimeError(
            f"world_size ({world_size}) is not equal to "
            f"tensor_model_parallel_size ({tensor_model_parallel_size}) x "
            f"pipeline_model_parallel_size ({pipeline_model_parallel_size})")

    # Build the tensor model-parallel groups.
    num_tensor_model_parallel_groups: int = (world_size //
                                             tensor_model_parallel_size)
    
    assert getattr(ps, "_TP", None) is None, ("tensor model parallel group is already initialized")
    group_ranks = []
    for i in range(num_tensor_model_parallel_groups):
        ranks = list(
            range(i * tensor_model_parallel_size,
                  (i + 1) * tensor_model_parallel_size))
        group_ranks.append(ranks)

    # message queue broadcaster is only used in tensor model parallel group
    ps._TP = ps.init_model_parallel_group(group_ranks,
                                    ps.get_world_group().local_rank,
                                    backend,
                                    use_message_queue_broadcaster=True,
                                    group_name="tp")

    # Build the pipeline model-parallel groups.
    num_pipeline_model_parallel_groups: int = (world_size //
                                               pipeline_model_parallel_size)
    
    assert getattr(ps, "_PP", None), (
        "pipeline model parallel group is already initialized")
    group_ranks = []
    for i in range(num_pipeline_model_parallel_groups):
        ranks = list(range(i, world_size, num_pipeline_model_parallel_groups))
        group_ranks.append(ranks)
    # pipeline parallel does not need custom allreduce
    ps._PP = ps.init_model_parallel_group(group_ranks,
                                    ps.get_world_group().local_rank,
                                    backend,
                                    use_custom_allreduce=False,
                                    group_name="pp")


def custom_init_world_group(ranks: list[int], local_rank: int,
                     backend: str) -> GroupCoordinator:
    return GroupCoordinator(
        group_ranks=[[0]],
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=False,
        group_name="world",
    )



def custom_init_model_parallel_group(
    group_ranks: list[list[int]],
    local_rank: int,
    backend: str,
    use_message_queue_broadcaster: bool = False,
    group_name: Optional[str] = None,
) -> GroupCoordinator:

    return GroupCoordinator(
        group_ranks=[[0]],
        local_rank=local_rank,
        torch_distributed_backend=backend,
        use_device_communicator=True,
        use_message_queue_broadcaster=use_message_queue_broadcaster,
        group_name=group_name,
    )


def _init_executor(self) -> None:
    """Initialize the worker and load the model."""
    assert self.parallel_config.world_size == 1, "UniProcExecutor only supports single GPU."
    # choose your GPU
    gpu_index = self.device_config.device.index
    print(f"gpu index {gpu_index} ")
    
    #os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)

    self.vllm_config.device_config.device = torch.device(f"cuda:{gpu_index}")

    # single worker (rpc_rank=0)
    self.driver_worker = WorkerWrapperBase(vllm_config=self.vllm_config, rpc_rank=0)

    # still need a dist url even for rank-0-only init
    init_url = get_distributed_init_method(get_ip(), get_open_port())

    init_kwargs = dict(
        vllm_config=self.vllm_config,
        local_rank=gpu_index,# ← what _create_worker(local_rank=…) used to set
        rank=0,
        distributed_init_method=init_url,
        is_driver_worker=True,
    )
    self.collective_rpc("init_worker", args=([init_kwargs],))
    self.collective_rpc("init_device")
    self.collective_rpc("load_model")



def _v10_init_executor(self) -> None:
    """Initialize the worker and load the model."""
    print(f"initializing LLM UniProcess worker")
    assert self.parallel_config.world_size == 1, "UniProcExecutor only supports single GPU."
    # choose your GPU
    gpu_index = "3"
    print(f"gpu index {gpu_index} ")
    
    #os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_index)
    self.device_config.device = torch.device(f"cuda:{gpu_index}")
    self.vllm_config.device_config.device = torch.device(f"cuda:{gpu_index}")

    
    print(f"self device config : {self.device_config} ")
    print(f"self vllm config : {self.vllm_config} ")


    # single worker (rpc_rank=0)
    self.driver_worker = WorkerWrapperBase(vllm_config=self.vllm_config, rpc_rank=0)

    # still need a dist url even for rank-0-only init
    init_url = get_distributed_init_method(get_ip(), get_open_port())
    print(f"received distributed init method")
    init_kwargs = dict(
        vllm_config=self.vllm_config,
        local_rank=gpu_index,# ← what _create_worker(local_rank=…) used to set
        rank=0,
        distributed_init_method=init_url,
        is_driver_worker=True,
    )
    self.collective_rpc("init_worker", args=([init_kwargs],))
    print(f"VLLM initialized worker")
    self.collective_rpc("init_device")
    print(f"VLLM initialized device")
    self.collective_rpc("load_model")
    print(f"VLLM loaded model")



def v10_patch_uniproc_executor_for_device():
    ps.init_world_group = custom_init_world_group
    ps.custom_init_model_parallel_group = custom_init_model_parallel_group
    UniProcExecutor._init_executor = _v10_init_executor



# monkey patch the function
def patch_uniproc_executor_for_device():
    #ps.init_world_group = init_world_group
    #ps.initialize_model_parallel = custom_initialize_model_parallel
    UniProcExecutor._init_executor = _init_executor


def patch_processor(processor):
    from types import MethodType
    from transformers.models.qwen2_vl import Qwen2VLImageProcessor, Qwen2VLProcessor
    from vllm.model_executor.models.qwen2_vl import Qwen2VLProcessingInfo
    
    def _patched_get_hf_processor(self, *, min_pixels=None, max_pixels=None) -> Qwen2VLProcessor:
        return processor

    def _patched_get_image_processor(self, *, min_pixels=None, max_pixels=None):
        proc = _patched_get_hf_processor(self, min_pixels=min_pixels, max_pixels=max_pixels)
        image_processor = proc.image_processor
        assert isinstance(image_processor, Qwen2VLImageProcessor)
        return image_processor

    # Bind methods to the class (affects all instances)
    Qwen2VLProcessingInfo.get_hf_processor   = MethodType(_patched_get_hf_processor, Qwen2VLProcessingInfo)
    Qwen2VLProcessingInfo.get_image_processor= MethodType(_patched_get_image_processor, Qwen2VLProcessingInfo)
