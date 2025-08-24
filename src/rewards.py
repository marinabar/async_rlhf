from utils_async_rewards import get_metrics_from_texts
import numpy as np
import torch

def get_reward_function(failure_reward, iou_coef=10, cd_coef=0, auc_coef=0, var_name="r"):
    def combined_reward(completions, answer):
        torch.cuda.synchronize()
        # Get individual rewards
        rewards = []
        # excepts = []
        pred_metrics = get_metrics_from_texts(
            completions, answer, max_workers=23, var_name=var_name)
        # print("MESHES", pred_meshes, flush=True)
        for m in pred_metrics:
            reward = 0
            iou = m["iou"] if m is not None else None
            cd =  m["cd"] if m is not None else None
            auc =  m["auc"] if m is not None else None
            if iou is None or cd is None:
                reward = failure_reward
            elif iou < 0:
                reward = 0
            else:
                #reward = np.clip(-1/6 * np.log10(cd), 0, 1) * cd_coef + iou * iou_coef + (np.clip((10 * auc - 4) / 6, 0, 1)) * auc_coef
                reward = iou * iou_coef
            rewards.append(reward)
        return rewards
    return combined_reward