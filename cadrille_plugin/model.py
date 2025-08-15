from vllm.model_executor.models.qwen2_vl import Qwen2VLForConditionalGeneration, Qwen2VLMultiModalProcessor, Qwen2VLProcessingInfo, Qwen2VLDummyInputsBuilder
from vllm.multimodal import MULTIMODAL_REGISTRY
from .cadrille import Cadrille
from vllm import ModelRegistry
from transformers import AutoProcessor
from .point_clouds import PCProcessor


@MULTIMODAL_REGISTRY.register_processor(PCProcessor,
                                        info=Qwen2VLProcessingInfo,
                                        dummy_inputs=Qwen2VLDummyInputsBuilder)
class CadrilleForCausalLM(Qwen2VLForConditionalGeneration):
    @classmethod
    def from_engine_args(cls, engine_args, **kwargs):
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

    def load_weights(self, weights):
        pc_w, pc_b = None, None
        def filtered():
            for name, w in weights:
                if name.endswith("point_encoder.projection.weight"):
                    pc_w = w
                    continue
                elif name.endswith("point_encoder.projection.bias"):
                    pc_b = w
                    continue
                yield name, w
        
        super().load_weights(filtered())

        if pc_b:
            p = self.model.point_encoder.projection.bias
            t = pc_b.to_torch(dtype=p.dtype, device=p.device) if hasattr(pc_b, "to_torch") else pc_b.to(p.dtype).to(p.device)
            p.copy_(t, non_blocking=True)

        if pc_w:
            p = self.model.point_encoder.projection.weight
            t = pc_w.to_torch(dtype=p.dtype, device=p.device) if hasattr(pc_w, "to_torch") else pc_w.to(p.dtype).to(p.device)
            p.copy_(t, non_blocking=True)


