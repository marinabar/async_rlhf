# my_plugin/point_cloud.py
import numpy as np
from vllm.multimodal.base import MultiModalDataItem, MultiModalDataParser, MultiModalProcessor

N_POINTS = 256


class PointCloudData(MultiModalDataItem):
    def __init__(self, points, is_pc, is_img, n_points):
        self.points = points
        self.is_pc = is_pc
        self.is_img = is_img
        self.n_points = n_points

class PointCloudParser(MultiModalDataParser):
    def parse(self, item):
        pc = item.get("points", None)
        return PointCloudData(
            points=pc,
            is_pc=item.get("is_pc", pc is not None),
            is_img=item.get("is_img", False),
            n_points=item.get("n_points", pc.shape[0] if pc is not None else 0)
        )

class PointCloudProcessor(MultiModalProcessor):
    def _get_data_parser(self):
        return PointCloudParser()

    def _process(self, data_list, **kwargs):
        pcs, is_pc, is_img = [], [], []
        for d in data_list:
            if d.is_pc and d.points is not None:
                pcs.append(d.points)
            else:
                pcs.append(np.zeros((N_POINTS, 3), dtype=np.float32))
            is_pc.append(d.is_pc)
            is_img.append(d.is_img)
        # vLLM will move these to tensors/devices and pass to your model.forward(**kwargs)
        return {
            "point_clouds": pcs,
            "is_pc": is_pc,
            "is_img": is_img,
        }
