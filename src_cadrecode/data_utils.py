import os
import torch
from qwen_vl_utils import process_vision_info



VISION_PATCH_MULTIPLE = 14 

def _assert_image_geometry(images, multiple: int):
    """Ensure all PIL images have identical size and are aligned to `multiple`."""
    sizes = [(im[0].width, im[0].height) for im in images]
    uniq = sorted(set(sizes))
    bad_align = [(w, h) for (w, h) in sizes if (w % multiple) or (h % multiple)]
    if len(uniq) > 1 or bad_align:
        msg = [
            "[collate] Image geometry mismatch detected!",
            f"  unique sizes: {uniq}",
            f"  required multiple: {multiple}",
        ]
        if bad_align:
            msg.append(f"  not aligned to multiple: {bad_align}")
        raise RuntimeError("\n".join(msg))


def _grids_equal(thw):
    try:
        if isinstance(thw, torch.Tensor):
            return torch.equal(thw, thw[0].expand_as(thw))
        return all(list(thw[i]) == list(thw[0]) for i in range(1, len(thw)))
    except Exception:
        return True


def to_vllm_requests(batch, processor, n_points=256):
    import re

    """
    Turn a batch of STLImageToCode items into vLLM request dicts.
    """
    reward_meta = []
    texts = []
    messages = []
    images = []
    videos = []
    requests = []
    #one_img_path = "/workspace-SR008.nfs2/users/barannikov/async_rlhf/tmp/dbg_vid_2.png"


    for i, m in enumerate(batch):
        path = f"tmp/dbg_photo_{i}.png"
        m["image"].save(path)
        msgs = [{
            "role": "user",
            "content": [
                {"type": "image", "image": m["image"]},
                {"type": "text",  "text":  m["instruction"]},
            ],
        }]
        messages.append(msgs)

        prompt = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        texts.append(prompt)

        reward_meta.append({
            "mesh_path": m.get("mesh_path"),
        })
        image_inputs, video_inputs = process_vision_info(msgs)
        images.append(image_inputs)
        videos.append(video_inputs)

        mm_data = {}

        if image_inputs is not None:
            mm_data['image'] = image_inputs

        llm_inputs = {
            'prompt': prompt,
            'multi_modal_data': mm_data,
        }
        requests.append(llm_inputs)

    _assert_image_geometry(images, multiple=VISION_PATCH_MULTIPLE)
    inputs = processor(text=texts, images=images,
                       padding=True, return_tensors="pt")


    thw = inputs.get("image_grid_thw", None)
    if thw is not None and not _grids_equal(thw):
        print(f"[collate] Mixed image grids detected: {thw}")
        raise RuntimeError("Batch contains samples with different image_grid_thw.")

    
    assert (len(texts) == len(images))

    return requests, inputs, reward_meta
    



def format_trainer_input(inputs, device, num_generations):
    # inputs returns input_ids, attention_mask, image key stuff
    inputs = {k: v.clone().detach().to(device).repeat_interleave(num_generations,  dim=0) for k, v in inputs.items()}
    return inputs



def get_top_samples(rewards, input_ids, attention_mask, completion_mask, pixel_values, image_grid_thw, local_vllm_responses, num_generations, device, top_k=None):
    batch_size = len(input_ids)
    N = rewards.numel() // num_generations
    rewards = rewards.view(N, num_generations)
    mean_rewards = rewards.mean(dim=1, keepdim=True)
    if top_k is None:
        top_k = num_generations
        
    abs_adv = torch.abs(rewards - mean_rewards)
    _, top_indices = torch.topk(abs_adv, top_k, dim=1)
    row_indices = torch.arange(N).unsqueeze(1).expand(-1, top_k).to(device)
    flattened_indices = (row_indices * num_generations + top_indices)
    flat = flattened_indices.reshape(-1)

    advantages = (rewards - mean_rewards).view(-1)[flattened_indices].reshape(N * top_k,
                                                                                  -1)
    inputs = {
        "input_ids": input_ids[flat],
        "attention_mask": attention_mask[flat],
        "completion_mask": completion_mask[flat],
        "pixel_values": pixel_values[flat],
        "image_grid_thw": image_grid_thw[flat],
    }
    

    return inputs, advantages, local_vllm_responses[flat]