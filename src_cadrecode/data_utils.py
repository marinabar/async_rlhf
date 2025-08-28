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

    """
    Turn a batch of STLImageToCode items into vLLM request dicts.
    """
    reward_meta = []
    texts = []
    messages = []
    #one_img_path = "/workspace-SR008.nfs2/users/barannikov/async_rlhf/tmp/dbg_vid_2.png"
    

    for i, m in enumerate(batch):
        path = f"tmp/dbg_photo_{i}.png"
        #m["image"].save(path)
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

    image_inputs, video_inputs = process_vision_info(messages)
    if image_inputs:
        image_inputs = [[im] for im in image_inputs]
    _assert_image_geometry(image_inputs, multiple=VISION_PATCH_MULTIPLE)
    inputs = processor(
        text=texts.copy(),
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt")


    thw = inputs.get("image_grid_thw", None)
    if thw is not None and not _grids_equal(thw):
        print(f"[collate] Mixed image grids detected: {thw}")
        raise RuntimeError("Batch contains samples with different image_grid_thw.")

    requests = []
    for i, text in enumerate(texts):
        mm = {}
        if image_inputs is not None and image_inputs[i] is not None:
            mm["image"] = [image_inputs[i]]
        requests.append({
            "prompt": text,
            "multi_modal_data": mm
        })
    
    assert (len(texts) == len(image_inputs))

    return requests, inputs, reward_meta
    



def format_trainer_input(model, inputs, device, num_generations):
    # inputs returns input_ids, attention_mask, image key stuff
    trainer_inputs = {k: v.clone().detach().to(device) for k, v in inputs.items()}
    # repeat the the answers
    _, expanded = model._expand_inputs_for_generation(
        expand_size=num_generations,
        input_ids=inputs["input_ids"],
        pixel_values=inputs.get("pixel_values"),
        image_grid_thw=inputs.get("image_grid_thw"),
    )
    trainer_inputs["pixel_values"] = expanded.get("pixel_values").to(model.device)
    trainer_inputs["image_grid_thw"] = expanded.get("image_grid_thw").to(model.device)
    trainer_inputs["input_ids"] = inputs["input_ids"].repeat_interleave(num_generations, dim=0).to(model.device)
    trainer_inputs["attention_mask"] = inputs["attention_mask"].repeat_interleave(num_generations, dim=0).to(model.device)

    return trainer_inputs



def get_top_samples(rewards, input_ids, attention_mask, completion_mask, pixel_values, image_grid_thw, local_vllm_responses, num_generations, device, top_samples=None):

    N = rewards.numel() // num_generations
    mean_rewards = rewards.mean(dim=1, keepdim=True)
    abs_adv = torch.abs(rewards - mean_rewards)
    _, top_indices = torch.topk(abs_adv, top_samples, dim=1)
    row_indices = torch.arange(N).unsqueeze(1).expand(-1, top_samples).to(device)
    flattened_indices = (row_indices * num_generations + top_indices)
    flat = flattened_indices.reshape(-1)
    advantages = (rewards - mean_rewards).view(-1)[flattened_indices].reshape(N * top_samples,-1)
    
    input_ids = input_ids[flat]
    attention_mask = attention_mask[flat]
    completion_mask= completion_mask[flat]
    if pixel_values is not None:
        B = N * num_generations
        P = pixel_values.size(0) // B
        D = pixel_values.size(1)

        pixel_values = pixel_values.view(B, P, D)[flat].reshape(-1, D)
    if image_grid_thw is not None:
        image_grid_thw = image_grid_thw[flat]



    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "completion_mask": completion_mask,
        "pixel_values": pixel_values,
        "image_grid_thw": image_grid_thw,
    }
    

    return inputs, advantages, local_vllm_responses[flat]