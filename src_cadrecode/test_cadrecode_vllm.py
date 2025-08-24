"""import torch
from PIL import Image
import requests
from transformers import Qwen2VLProcessor, AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info
import multiprocessing as mp
import os 
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'

if __name__ == "__main__":
    # 1. Set the start method right at the beginning
    try:
        mp.set_start_method("spawn", force=True)
        print("Multiprocessing start method set to 'spawn'.")
    except RuntimeError:
        pass
    # 1. Load Model and Processor (Use the standard one)
    model_path = "/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/train/work_dirs/qwen2vl_image2code_stls_v2_mix/checkpoint-49600" # Or your sft_model_path
    processor = AutoProcessor.from_pretrained(model_path,
                                                padding_side="left",
                                                data_format="channels_first",
                                                )
    llm = LLM(model=model_path, enforce_eager=True, limit_mm_per_prompt={"image": 1})

    # 2. Prepare a sample
    url = "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-VL/assets/demo.jpeg"
    image = Image.open(requests.get(url, stream=True).raw).convert("RGB")
    message = [{'role': 'user', 'content': [{'type': 'image'}, {'type': 'text', 'text': 'Describe the image.'}]}]
    prompt_text = processor.apply_chat_template(message,
        tokenize=False,
        add_generation_prompt=True
    )
    images, videos, = process_vision_info(message)
    # 3. Generate
    sampling_params = SamplingParams(max_tokens=128, temperature=0.7)
    outputs = llm.generate(
        prompt=prompt_text,
        multi_modal_data={"image": images},
        sampling_params=sampling_params
    )

    # 4. Check output
    print(outputs[0].outputs[0].text)"""
import os
os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
from PIL import Image
from transformers import AutoProcessor
from vllm import LLM, SamplingParams
from qwen_vl_utils import process_vision_info
MODEL_PATH = '/workspace-SR008.nfs2/users/zhemchuzhnikov/iterative_generation/train/work_dirs/qwen2vl_image2code_stls_v2_mix/checkpoint-49600'

IMAGE_PATH = '/workspace-SR008.nfs2/users/barannikov/async_rlhf/tmp/dbg_photo_7.png'


if __name__ == '__main__':
    llm = LLM(
        model=MODEL_PATH,
        tensor_parallel_size=1,
        limit_mm_per_prompt={'image': 1, 'video': 1},
    )

    sampling_params = SamplingParams(
        temperature=0.1, top_p=0.001, repetition_penalty=1.05, max_tokens=1000,
        stop_token_ids=[],
    )

    messages = [
        {'role': 'user', 'content': [
            {
                'type': 'image',
                'image': IMAGE_PATH,
            },


            {
                'type': 'text',
                'text': 'Generate CadQuery v2 code for this 3-D shape. Return only Python code that assigns the final solid to variable `result`.',
                #'text':'Generate cadquery code',
            },
        ]},
    ]

    processor = AutoProcessor.from_pretrained(MODEL_PATH)
    print(processor.image_processor)
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True,
    )
    image_inputs, video_inputs = process_vision_info(messages)

    mm_data = {}
    if image_inputs is not None:
        mm_data['image'] = image_inputs

    llm_inputs = {
        'prompt': prompt,
        'multi_modal_data': mm_data,
    }

    req = [llm_inputs for _ in range(8)]
    outputs = llm.generate(req, sampling_params=sampling_params)
    for i, out in enumerate(outputs):
        generated_text = out.outputs[0].text

        print(generated_text)