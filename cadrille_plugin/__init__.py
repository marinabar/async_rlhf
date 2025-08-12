from vllm import ModelRegistry, MULTIMODAL_REGISTRY
from .model import CADRecodeMMForCausalLM
from .point_cloud import PointCloudProcessor

def register():
    ModelRegistry.register_model(
        "Cadrille",
        "cadrille_plugin.model:CADRecodeMMForCausalLM"
    )
    MULTIMODAL_REGISTRY.register_modality(
        "point_cloud",  # name you'll use in multimodal_data
        "cadrille_plugin.point_cloud:PointCloudProcessor"
    )