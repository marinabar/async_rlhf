import torch.nn.functional as F
import torch
from torch import nn

import copy
import os

import numpy as np
from qwen_vl_utils import process_vision_info

def to_vllm_requests(batch, processor, n_points=256):

    """
    Turn a batch of RealDatasetMM items into vLLM request dicts.
    """
    reward_meta = []
    is_pc = [0] * len(batch)
    is_img = [0] * len(batch)
    texts = []
    image_inputs = []
    video_inputs = []
    point_clouds = []

    for i, m in enumerate(batch):
        if 'video' in m.keys():
            is_img[i] = 1
            messages = [{
                'role': 'user',
                'content': [
                    {'type': 'video', 'video': m['video'], 'fps': 1.0},
                    {'type': 'text', 'text': m['description']}
                ]
            }]
        else:
            if 'point_cloud' in m.keys():
                is_pc[i] = 1
            messages = [{
                'role': 'user',
                'content': [
                    {'type': 'text', 'text': m['description']}
                ]
            }]        
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        image_input, video_input = process_vision_info(messages)
        if is_pc[i]:
            points_inputs = ''.join(n_points * [processor.tokenizer.pad_token])
            text = points_inputs + text
        
        pc = m["point_cloud"].astype(np.float32) if is_pc[i] else None
        point_clouds.append({
                "points": pc,
                "is_pc": 1 if is_pc[i] else 0,
                "is_img": 0 if is_pc[i] else 1,
        })

        reward_meta.append({
            "mesh": m.get("mesh"),
            "mesh_path": m.get("mesh_path"),
            "idx": m.get("idx"),
        })

        texts.append(text)
        video_inputs.append(video_input)
        image_inputs.append(image_input)


    inputs = processor(
        text=texts,
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt")
    
    requests = [{"prompt": entry.tolist(), "multi_modal_data": {"image" : image_inputs[i], "video": video_inputs[i], "point_cloud": point_clouds[i]}} 
                for i, entry in enumerate(inputs['input_ids'])]

    return requests, inputs, reward_meta, is_pc, is_img
    



def format_trainer_input(inputs, point_cloud_mm, is_pc, is_img, device, num_generations, n_points):
    # inputs returns input_ids, attention_mask, pixel_values_videos, video_grid_thw

    inputs['point_clouds'] = torch.stack([torch.tensor(m['points']) if is_pc[i]
                                          else torch.zeros(n_points, 3) for i, m in enumerate(point_cloud_mm)])
    inputs['is_pc'] = torch.tensor(is_pc, dtype=torch.bool)
    inputs['is_img'] = torch.tensor(is_img, dtype=torch.bool)

    inputs = {k: v.to(device).repeat_interleave(num_generations,  dim=0) for k, v in inputs.items()}
    return inputs



def get_top_samples(rewards, input_ids, attention_mask, completion_mask, point_clouds, local_vllm_responses, is_pc, is_img, pixel_values_videos, video_grid_thw, num_generations, device, top_k=None, ):
    batch_size = len(input_ids)
    N = rewards.numel() // num_generations
    rewards = rewards.view(batch_size, num_generations)
    mean_rewards = rewards.mean(dim=1).repeat_interleave(num_generations)
    if top_k is None:
        top_k = num_generations
        
    abs_adv = torch.abs(rewards - mean_rewards.view(batch_size, num_generations))
    _, top_indices = torch.topk(abs_adv, top_k, dim=1)
    row_indices = torch.arange(batch_size).unsqueeze(1).expand(-1, top_k).to(device)
    flattened_indices = (row_indices * num_generations + top_indices)
    flat = flattened_indices.reshape(-1)

    advantages = (rewards.view(-1) - mean_rewards)[flattened_indices].reshape(batch_size * top_k,
                                                                                  -1)
    inputs = {
        "input_ids": input_ids[flat],
        "attention_mask": attention_mask[flat],
        "completion_mask": completion_mask[flat],
        "point_clouds": point_clouds[flat],
        "is_pc": is_pc[flat],
        "is_img": is_img[flat],
        "pixel_values_videos": pixel_values_videos[flat] if pixel_values_videos is not None else None,
        "video_grid_thw": video_grid_thw[flat] if video_grid_thw is not None else None,
    }
    

    return inputs, advantages, local_vllm_responses[flat]


def grpo_loss(model, rollout_data, processor, reward_function, epsilon_high=0.2, epsilon_low=0.2, top_samples=None, logger=None):
    pass

def compute_log_probs(model, batch, logits_to_keep):
    """
    Computes the log probabilities for a batch of tokens.

    Args:
        model: The language model.
        input_ids (torch.Tensor): Token IDs for input sequences.
        attention_mask (torch.Tensor): Attention mask for input sequences.
        logits_to_keep (int): Number of tokens to keep from the end of the sequence.

    Returns:
        torch.Tensor: Log probabilities of the selected tokens.

    Explanation:
        1. Gets logits from the model for the input sequence.
        2. Selects logits for all tokens except the last one (as we predict next tokens).
        3. Selects only the last 'logits_to_keep' tokens from both logits and input_ids.
        4. Computes log probabilities for these tokens using selective_log_softmax.
    """
    # print(input_ids.shape, attention_mask.shape, point_cloud.shape, flush=True)
    input_ids, attention_mask, point_cloud, is_pc, is_img, pixel_values_videos, video_grid_thw = batch
    if pixel_values_videos is not None:
        pixel_values_videos = pixel_values_videos.to(model.device)
    if video_grid_thw is not None:
        video_grid_thw = video_grid_thw.to(model.device)
    # print("SHAPES LOG PROB:", input_ids.shape, attention_mask.shape, point_cloud.shape, is_pc.shape, pixel_values_videos.shape, video_grid_thw.shape, flush=True)
    logits = model(
        input_ids=input_ids.clone(),
        attention_mask=attention_mask.clone(),
        point_clouds=point_cloud.clone(),
        is_pc=is_pc.to(model.device),
        is_img=is_img.to(model.device),
        pixel_values_videos=pixel_values_videos,
        video_grid_thw=video_grid_thw).logits[:, :-1, :]
    input_ids = input_ids[:, -logits_to_keep:]
    logits = logits[:, -logits_to_keep:, :]
    return selective_log_softmax(logits, input_ids)



def create_completion_mask(completion_ids, eos_token_id):
    """
    Creates a mask for completion tokens that excludes tokens after the EOS token.
    """
    is_eos = completion_ids == eos_token_id
    eos_idx = torch.full((is_eos.size(0),), is_eos.size(1), dtype=torch.long, device=completion_ids.device)
    mask_exists = is_eos.any(dim=1)
    eos_idx[mask_exists] = is_eos.int().argmax(dim=1)[mask_exists]
    sequence_indices = torch.arange(is_eos.size(1), device=completion_ids.device).expand(is_eos.size(0), -1)
    return (sequence_indices <= eos_idx.unsqueeze(1)).int()


def selective_log_softmax(logits, input_ids):
    """
    Computes log probabilities for specific tokens in the vocabulary.

    Args:
        logits (torch.Tensor): The raw logits output from the model.
        input_ids (torch.Tensor): The token IDs for which we want the log probabilities.

    Returns:
        torch.Tensor: Log probabilities of the selected tokens.

    Explanation:
        1. Applies log softmax to convert logits to log probabilities over the vocabulary.
        2. Uses gather to extract only the log probabilities corresponding to the input_ids.
        3. Removes the extra dimension to match the original shape of input_ids.
    """
    log_probs = F.log_softmax(logits, dim=-1)
    return log_probs.gather(dim=-1, index=input_ids.unsqueeze(-1)).squeeze(-1)