from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm import ModelRegistry
from .point_clouds import PointCloudPlugin

MULTIMODAL_REGISTRY.register_plugin(PointCloudPlugin())
ModelRegistry.register_model("Cadrille", "cadrille_plugin.model:CadrilleForCausalLM")