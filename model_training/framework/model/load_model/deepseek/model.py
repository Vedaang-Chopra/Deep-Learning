from dataclasses import dataclass
import torch
import math
import torch.nn as nn
from torch.nn import functional as F

from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers import GPT2LMHeadModel

from model_training.framework.model.components.attention.self_attn import FlashCausalSelfAttention
from model_training.framework.model.components.ffn.swiglu import SwiGLU
from model_training.framework.model.load_model.configs.gpt2 import GPT2Config



class MLP(SwiGLU):
    
    def __init__(self, config):
        super().__init__(config=config)
        pass

class Expert(SwiGLU):

    def __init__(self, config):
        super().__init__(config=config)
        pass

class SharedExpert(SwiGLU):

    def __init__(self, config):
        super().__init__(config=config)
        pass
    
