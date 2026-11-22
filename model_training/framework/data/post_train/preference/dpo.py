import torch 
import torch.nn as nn
from torch.utils.data import Dataset, IterableDataset
from torch.nn.utils.rnn import pad_sequence

import random
from torch.utils.data import Sampler


class PreferenceDataset(Dataset):
    @staticmethod
    def encode_preference(prompt, response, prompt_text, prompt_tokens, tokenizer):
        full_text = tokenizer.apply_chat_template(
            prompt + [{"role": "assistant", "content": response}], tokenize=False, add_generation_prompt=False)

        if not full_text.startswith(prompt_text):
            raise ValueError("Chat template prefix mismatch")
        
        completion_text = full_text[len(prompt_text):]
        completion_tokens = tokenizer.encode(completion_text, add_special_tokens=False)
        return prompt_tokens + completion_tokens

    def text_cleanup(self, prompt, chosen, rejected, tokenizer):
        # 1. Normalize prompt
        if isinstance(prompt, str):
            prompt = [{"role": "user", "content": prompt}]

       # 2. Validate responses
        if not isinstance(chosen, str) or not isinstance(rejected, str):
            raise TypeError("Responses must be strings")

        if not chosen.strip() or not rejected.strip():
            self.stats["empty_response"] += 1
            return None

        if chosen.strip() == rejected.strip():
            self.stats["identical_response"] += 1
            return None

        # 3. Tokenize prompt once
        prompt_text = tokenizer.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True)
        prompt_tokens = tokenizer.encode(prompt_text, add_special_tokens=False)
        return prompt, prompt_text, prompt_tokens

    def __init__(self, data, tokenizer, max_length=2048):

        self.encoded_texts = []

        self.stats = {
            "total": len(data),
            "empty_response": 0,
            "identical_response": 0,
            "exceeds_max_length": 0,
            "accepted": 0
        }
        
        for entry in data:
            prepared = self.text_cleanup(entry["prompt"], entry["chosen"], entry["rejected"], tokenizer)
            if prepared is None:
                continue
            prompt, prompt_text, prompt_tokens = prepared
            
            chosen_tokens = self.encode_preference(prompt, entry["chosen"], prompt_text, prompt_tokens, tokenizer)
            rejected_tokens = self.encode_preference(prompt, entry["rejected"], prompt_text, prompt_tokens, tokenizer)

            n = len(prompt_tokens)

            if not (0 < n < len(chosen_tokens) and n < len(rejected_tokens)):
                raise ValueError("Invalid completion length")

            if max_length is not None and max(len(chosen_tokens), len(rejected_tokens)) > max_length:
                self.stats["exceeds_max_length"] += 1
                continue

            self.encoded_texts.append({"prompt": prompt_tokens, "chosen": chosen_tokens, "rejected": rejected_tokens})
            self.stats["accepted"] += 1

        
    def __getitem__(self, index):
        return self.encoded_texts[index]

    def __len__(self):
        return len(self.encoded_texts)  
    


def custom_collate_fn(
    batch, 
    pad_token_id = 505256,
    allowed_max_length= None, 
    mask_prompt_tokens=True,
    device = "cpu"
):
    # Initialize lists to hold batch data
    batch_data = {}

    # Determine the longest sequence to set a common padding length
    # max_len = max(len(item[key]) for item in batch for key in ["chosen", "rejected"])
    
    for key in ["chosen", "rejected"]:
        sequences = []
        completion_masks = []
        
        for item in batch:
            ids = torch.tensor(item[key], dtype=torch.long)
            prompt_len = len(item["prompt"])
            
            mask = torch.zeros(len(ids), dtype=torch.bool)
            mask[prompt_len:] = True
            
            sequences.append(ids)
            completion_masks.append(mask)
            
            batch_data[key] = pad_sequence(sequences, batch_first=True, padding_value=pad_token_id)

            batch_data[f"{key}_mask"] = pad_sequence(completion_masks,batch_first=True,padding_value=False)

            batch_data[f"{key}_attention_mask"] = (torch.arange(batch_data[key].size(1))[None, :] < torch.tensor([len(x) for x in sequences])[:, None])
    
    return batch_data



class LengthBucketSampler(Sampler):
    
    def __init__(self, dataset, batch_size, seed=42):
        self.dataset = dataset
        self.batch_size = batch_size
        self.seed = seed
        self.epoch = 0
        
    def __iter__(self):
        rng = random.Random(self.seed + self.epoch)
        
        indices = list(range(len(self.dataset)))
        rng.shuffle(indices)
        
        # Shuffle first, then sort within large pools
        pool_size = self.batch_size * 50
        
        batches =[]
        for start in range(0, len(indices), pool_size):
            
            pool = indices[start:start+ pool_size]
            
            pool.sort(key = lambda i:max(len(self.dataset[i]["chosen"]), len(self.dataset[i]["chosen"])))
            
            for j in range(0,len(pool), self.batch_size):
                batches.append(pool[j:j+self.batch_size])
        
        rng.shuffle(batches)
        self.epoch += 1
        yield from batches
        
    def __len__(self):
        return (len(self.dataset) + self.batch_size - 1) // self.batch_size