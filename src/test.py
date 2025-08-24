# test_cadrille_vllm.py
import sys, numpy as np
from PIL import Image
from vllm import LLM, SamplingParams
import importlib
from transformers import AutoProcessor
from qwen_vl_utils import process_vision_info
from grpo_trainer import to_vllm_requests

import sys
sys.path.append("/workspace-SR008.nfs2/users/barannikov/async_rlhf") 

import cadrille_plugin 

print(f"Imported the plugin and vLLM module")

# 1) Bring up the engine
llm = LLM(
    model="/workspace-SR008.nfs2/users/barannikov/cadrille/models/cadrille",
    dtype="bfloat16",                      # or "bfloat16" if your GPU supports it
    device="cuda:0",
    gpu_memory_utilization=0.9,
)
sp = SamplingParams(temperature=0.0, max_tokens=400)

processor = AutoProcessor.from_pretrained("Qwen/Qwen2-VL-2B-Instruct",
                                    min_pixels=256 * 28 * 28,
                                    max_pixels=1280 * 28 * 28,
                                    padding_side="left",
                                    do_rescale=False
                                    )
print("Initialized vllm")
# 2) Text-only sanity check
outs = llm.generate([{"prompt": "USER: Say hello.\nASSISTANT:"}], sp)
print("text:", outs[0].outputs[0].text)


# assume: from your_module import to_vllm_requests

def rand_video(frames=4, h=256, w=256):
    return [Image.fromarray(np.random.randint(0, 255, (h, w, 3), np.uint8)) for _ in range(frames)]

batch = [
    {"video": rand_video(), "description": f"Summarize video #{i} briefly."}
    for i in range(2)
]

# 3) build vLLM requests
requests, inputs, reward_meta, is_pc, is_img, point_cloud_mm = to_vllm_requests(batch, processor, n_points=256)
print(requests)
# 5) generate
outputs = llm.generate(requests, sp)

for i, r in enumerate(outputs):
    print(f"\n=== SAMPLE {i} ===")
    print(r.outputs[0].text if r.outputs else "")



# point clouds not implemented yet
"""
N = 512

pc = np.random.randn(N, 3).astype("float32")
messages = [{
  "role": "user",
  "content": [
    {"type": "text",  "text":  "What geometric structure do you see"},
  ],
}]
prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

req_pc = {
    "prompt": prompt,
    "multi_modal_data": {
        "point_cloud": {
            "points": pc,
            "is_pc": True,
            "is_img": 0,
            "n_points": N,
        }
    },
}
outs = llm.generate([req_pc], sp)
print("poin cloud output:", outs[0].outputs[0].text)"""
