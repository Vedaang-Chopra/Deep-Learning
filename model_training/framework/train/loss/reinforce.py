import torch
import torch.nn.functional as F




def extract_token_logprobs(rollout):
    prompt = rollout["prompt_ids"]