from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm import ModelRegistry

ModelRegistry.register_model("Cadrille", "cadrille_plugin.model:CadrilleForCausalLM")