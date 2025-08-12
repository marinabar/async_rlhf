from vllm.model_executor.models.qwen2_vl import Qwen2VLForCausalLM as VllmQwen2VL
from .cadrille import Cadrille
from transformers import AutoProcessor


class CadrilleForCausalLM(VllmQwen2VL):
    
    @classmethod
    def from_engine_args(cls, engine_args, **kwargs):
        # Load your Cadrille instead of HF auto loader
        model = Cadrille.from_pretrained(
            engine_args.model,  # path to safetensors + config.json
            torch_dtype=engine_args.dtype,
            device_map=None,  # vLLM handles placement
        )

        processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct",
                                            min_pixels=256 * 28 * 28,
                                            max_pixels=1280 * 28 * 28,
                                            padding_side="left",
                                            )
        return cls(model.config, model=model, processor=processor)

    def _forward_hf(self, **hf_kwargs):
        return self.model(**hf_kwargs)