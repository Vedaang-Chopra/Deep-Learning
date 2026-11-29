import torch 
from torch.nn import functional as F


def reverse_kl(student_response_logits, teacher_response_logits):
    
    student_log_probs = F.log_softmax(student_response_logits.float(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_response_logits.float(), dim=-1)
    
    # Why exp here ? 
    student_probs = student_log_probs.exp()
    teacher_probs = teacher_log_probs.exp()
    
   
    
    
    loss = (student_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1).mean()
    
    return  loss




def forward_kl(student_response_logits, teacher_response_logits):
    
    student_log_probs = F.log_softmax(student_response_logits.float(), dim=-1)
    teacher_log_probs = F.log_softmax(teacher_response_logits.float(), dim=-1)
    
    # Why exp here ? 
    student_probs = student_log_probs.exp()
    teacher_probs = teacher_log_probs.exp()
    

    loss = (teacher_probs * (student_log_probs - teacher_log_probs)).sum(dim=-1).mean()
    
    return  loss
    
    

print("Shape:", forward_kl.shape)
print("Mean forward KL:", forward_kl.mean().item())
     assert student_response_logits.shape == teacher_response_logits.shape
        assert student_response_logits.shape[:2] == response_ids.shape