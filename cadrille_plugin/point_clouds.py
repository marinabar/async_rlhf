# cadrille_plugin/point_cloud_plugin.py
import numpy as np
from vllm.multimodal.base import MultiModalPlugin, MultiModalInputs
from vllm.inputs import InputContext

N_POINTS = 256

class PointCloudPlugin(MultiModalPlugin):
    def get_data_key(self) -> str:
        return "point_cloud"

    def _default_input_mapper(self, ctx: InputContext, data) -> MultiModalInputs:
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
        return MultiModalInputs(out)

    def _default_max_multimodal_tokens(self, ctx: InputContext) -> int:
        # bookkeeping only; not text tokens
        return 1
