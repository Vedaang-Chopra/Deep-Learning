import ast 
import re
import operator
from fractions import Fraction
import numpy as np
from collections import Counter

from inference import generate_rollouts
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv
}






def extract_answer(response):
    matches = re.findall(r"<answer>(.*?)</answer>", response, flags=re.DOTALL)
    return matches[0].strip() if len(matches) == 1 else None


def evaluate_expression(expression, numbers):
    if not re.fullmatch(r"[0-9+\-*/()\s]+", expression):
        raise ValueError("Invalid characters")

    tree = ast.parse(expression.strip(), mode="eval")
    used_numbers = []

    def evaluate(node):
        if isinstance(node, ast.Constant):
            if type(node.value) is not int:
                raise ValueError("Invalid number")

            used_numbers.append(node.value)
            return Fraction(node.value)

        if isinstance(node, ast.BinOp):
            op = OPERATORS.get(type(node.op))

            if op is None:
                raise ValueError("Invalid operator")

            return op(
                evaluate(node.left),
                evaluate(node.right)
            )

        raise ValueError("Invalid expression")

    result = evaluate(tree.body)

    if Counter(used_numbers) != Counter(numbers):
        raise ValueError("Incorrect number usage")

    return result

def reward_function(response, sample):
    expression = extract_answer(response)
    
    if expression is None:
        return 0.0  
    
    numbers = sample["metadata"]["numbers"]
    target = sample["metadata"]["target"]

    try:
        result = evaluate_expression(expression, numbers)
        return float(result == target)

    except Exception:
        return 0.0
    
    
def evaluate_dataset(model, tokenizer, dataset, device, n_rollouts=8):
    results = []

    for i in range(len(dataset)):
        sample = dataset[i]

        responses, lengths = generate_rollouts(model, tokenizer, sample, device, n=n_rollouts)

        rewards = [
            reward_function(r, sample)
            for r in responses
        ]

        results.append({
            "question_id": i,
            "pass@1": np.mean(rewards),
            "pass@8": max(rewards),
            "avg_tokens": np.mean(lengths),
            "reward_std": np.std(rewards),
            "mixed_group": min(rewards) != max(rewards)
        })

    return pd.DataFrame(results)