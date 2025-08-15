from typing import List, Optional

import torch
import vllm
import vllm.executor.uniproc_executor as ue
from vllm.worker.worker_base import WorkerWrapperBase
from vllm.utils import get_distributed_init_method, get_ip, get_open_port

def _init_executor(self) -> None:
    """Initialize the worker and load the model.
    """
    d = self.vllm_config.device_config.device
    d = torch.device(d) if not isinstance(d, torch.device) else d
    if d.type != "cuda":
        raise ValueError(f"Expected CUDA device, got {d}")
    idx = 0 if d.index is None else d.index
    torch.cuda.set_device(idx)

    self.driver_worker = WorkerWrapperBase(vllm_config=self.vllm_config,
                                            rpc_rank=0)
    distributed_init_method = get_distributed_init_method(
        get_ip(), get_open_port())
    local_rank = idx
    rank = 0
    kwargs = dict(
        vllm_config=self.vllm_config,
        local_rank=local_rank,
        rank=rank,
        distributed_init_method=distributed_init_method,
        is_driver_worker=(not self.parallel_config)
        or (rank % self.parallel_config.tensor_parallel_size == 0),
    )
    self.collective_rpc("init_worker", args=([kwargs], ))
    self.collective_rpc("init_device")
    self.collective_rpc("load_model")

# monkey patch the function
def patch_uniproc_executor_for_device():
    ue.UniProcExecutor._init_executor = _init_executor
