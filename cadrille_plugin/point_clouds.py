# cadrille_plugin/point_cloud_plugin.py
import numpy as np
from vllm.multimodal.base import MultiModalPlugin
from vllm.multimodal.inputs import MultiModalKwargs, MultiModalFieldConfig
from vllm.inputs import InputContext

from vllm.multimodal.parse import MultiModalDataParser, MultiModalDataItems, ProcessorBatchItems
from vllm.model_executor.models.qwen2_vl import Qwen2VLMultiModalDataParser, Qwen2VLMultiModalProcessor

import torch

N_POINTS = 256
"""
class PointCloudPlugin(MultiModalPlugin):
    def get_data_key(self) -> str:
        return "point_cloud"

    def _default_input_mapper(self, ctx: InputContext, data, **mm_processor_kwargs) -> MultiModalKwargs:
        items = data if isinstance(data, list) else [data]
        pcs, is_pc, is_img = [], [], []
        for item in items:
            if isinstance(item, dict):
                pc = item.get("points")
                flag_pc = 1 if item["is_pc"] else 0
                flag_img =  1 if item["is_img"] else 0
            elif isinstance(item, np.ndarray):
                pc, flag_pc, flag_img = item, True, False
            else:
                raise TypeError(f"Unsupported point_cloud item: {type(item)}")

            arr = np.asarray(pc, dtype=np.float32) if (pc is not None and flag_pc == 1) else np.zeros((N_POINTS, 3), np.float32)

            if arr.ndim != 2 or arr.shape[1] != 3:
                raise TypeError("point_cloud.points must have shape (N, 3)")
            pcs.append(arr)
            is_pc.append(flag_pc)
            is_img.append(flag_img)

        out = {
            "point_clouds": pcs if len(items) > 1 else pcs[0],
            "is_pc":        is_pc if len(items) > 1 else is_pc[0],
            "is_img":       is_img if len(items) > 1 else is_img[0],
        }
        return MultiModalKwargs(out)

    def _default_max_multimodal_tokens(self, ctx: InputContext) -> int:
        # bookkeeping only; not text tokens
        return 1
"""
class PointCloudProcessorItems(ProcessorBatchItems[object]):
    def __init__(self, data):
        # `data` can be a list of your pc dicts/arrays
        super().__init__(data, "point_cloud")

    # HF processor won’t consume point clouds → nothing to send
    def get_processor_data(self) -> dict[str, object]:
        return {}

    # If you want to pass anything straight to the model side (rare):
    def get_passthrough_data(self) -> dict[str, object]:
        items = self.data if isinstance(self.data, list) else [self.data]
        pcs, is_pc, is_img = [], [], []
        for item in items:
            if isinstance(item, dict):
                pc = item.get("points")
                flag_pc = 1 if item["is_pc"] else 0
                flag_img =  1 if item["is_img"] else 0
            elif isinstance(item, np.ndarray):
                pc, flag_pc, flag_img = item, 1, 0
            else:
                raise TypeError(f"Unsupported point_cloud item: {type(item)}")

            arr = np.asarray(pc, dtype=np.float32) if (pc is not None and flag_pc == 1) else np.zeros((N_POINTS, 3), np.float32)

            if arr.ndim != 2 or arr.shape[1] != 3:
                raise TypeError("point_cloud.points must have shape (N, 3)")
            pcs.append(torch.from_numpy(arr))
            is_pc.append(flag_pc)
            is_img.append(flag_img)

        out = {
            "point_clouds": pcs,
            "is_pc":        is_pc,
            "is_img":       is_img,
        }
        return out


class PCParser(Qwen2VLMultiModalDataParser):    
    def parse_mm_data(self, mm_data):
        # Let the base parser handle built-ins (image/video/audio)
        known = {k: v for k, v in mm_data.items() if k != "point_cloud"}
        items = super().parse_mm_data(known)
        if "point_cloud" in mm_data:
            items["point_cloud"] =  PointCloudProcessorItems([mm_data["point_cloud"]])

        return MultiModalDataItems(items)


class PCProcessor(Qwen2VLMultiModalProcessor):
    def _get_data_parser(self):
        return PCParser()
    
    def _get_mm_fields_config(self,hf_inputs, hf_processor_mm_kwargs):
        cfg = super()._get_mm_fields_config(hf_inputs, hf_processor_mm_kwargs)
        cfg.update(dict(
            point_clouds=MultiModalFieldConfig.batched("point_cloud"),
            is_pc=       MultiModalFieldConfig.batched("point_cloud"),
            is_img=      MultiModalFieldConfig.batched("point_cloud"),
        ))
        return cfg

    def _validate_mm_placeholders(
        self,
        mm_placeholders,
        mm_item_counts,
        allow_missing=False):       
        filtered_counts = {k: v for k, v in mm_item_counts.items()
                           if k != "point_cloud"}
        return super()._validate_mm_placeholders(
            mm_placeholders=mm_placeholders, mm_item_counts=filtered_counts, allow_missing=True
        )

