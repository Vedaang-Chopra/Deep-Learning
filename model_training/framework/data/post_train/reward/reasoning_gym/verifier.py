import ast 
import re
import operator
from fractions import Fraction
import numpy as np
from collections import Counter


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
    
