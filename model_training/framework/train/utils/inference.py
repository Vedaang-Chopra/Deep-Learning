from dataclasses import dataclass
import torch 
from torch.nn import functional as F



@dataclass
class RolloutBatch:
    input_ids: torch.Tensor
    attention_mask:torch.Tensor
    response_mask:torch.Tensor
    prompt_length:int
    
    @property
    def response_ids(self):
        return self.input_ids[:, self.prompt_length:]
    
    @property
    def response_lengths(self):
        return self.response_mask.sum(dim=-1)




def tokenize_prompts(tokenizer, content, device):
    if isinstance(content, str):
        content = [content]
    elif content and isinstance(content[0], dict):
        conversations = [content]
    else:
        conversations = [[{"role": "user", "content": text}]
            for text in content ]
    
    prompts = [tokenizer.apply_chat_template([{"role": "user", "content": text}],
                                            tokenize=False,
                                            add_generation_prompt=True,
                                            enable_thinking=False) for text in content]
    return tokenizer(prompts, padding=True, return_tensors="pt", add_special_tokens=False).to(device)

## More for the purpose of generating Rollouts -> Understand the masking part first
@torch.no_grad()
def generate_hf_trajectory(model, inputs, **generation_kwargs):
    prompt_length = inputs["input_ids"].shape[1]
    trajectory = model.generate(**inputs, **generation_kwargs, return_dict_in_generate=False)

    response_ids = trajectory[:, prompt_length:]
    eos_ids = generation_kwargs.get("eos_token_id", model.generation_config.eos_token_id)
    
    if isinstance(eos_ids, int):
        eos_ids = [eos_ids]
        
    is_eos = torch.isin(response_ids, response_ids.new_tensor(eos_ids or []))
    response_mask = (is_eos.long().cumsum(dim=-1) - is_eos.long()) == 0
    
    n = trajectory.shape[0] // inputs["input_ids"].shape[0]
    prompt_mask = inputs["attention_mask"].repeat_interleave(n, dim=0)
    attention_mask = torch.cat([prompt_mask, response_mask.long()],dim=-1)
    
    return RolloutBatch(
        input_ids=trajectory,
        attention_mask=attention_mask,
        response_mask=response_mask,
        prompt_length=prompt_length
    )


## More for the purpose of string understanding and doing inference 
def generate_hf_rollout(model, tokenizer, content, DEVICE, n=8):
    inputs = tokenize_prompts(tokenizer, content, DEVICE)
    rollout = generate_hf_trajectory(
        model, inputs,
        max_new_tokens=1024, do_sample=True,
        temperature=0.8, top_p=1.0, top_k=0,
        num_return_sequences=n, pad_token_id=tokenizer.pad_token_id)

    responses = tokenizer.batch_decode(rollout.response_ids, skip_special_tokens=True)
    lengths = rollout.response_lengths.tolist()
    return responses, lengths


def forward_logits(model, input_ids, attention_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    return outputs.logits


def align_response_logits(logits, prompt_length):
    return logits[:, prompt_length - 1:-1, :]


def get_log_probs(logits):
    return F.log_softmax(logits.float(), dim=-1)


def get_token_log_probs(logits, token_ids):
    log_probs = get_log_probs(logits)
    return log_probs.gather(dim=-1, index=token_ids.unsqueeze(-1)).squeeze(-1)

def get_entropy(logits):
    log_probs = get_log_probs(logits)
    return -(log_probs.exp() * log_probs).sum(dim=-1)



