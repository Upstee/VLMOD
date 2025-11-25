import os
from typing import List


def save_results(
    results: List[List[int]],
    output_path: str
):
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    with open(output_path, 'w') as f:
        for result in results:
            if len(result) != 3:
                raise ValueError(f"Each result must have 3 values, got {len(result)}")
            
            for val in result:
                if val not in [0, 1]:
                    raise ValueError(f"Result values must be 0 or 1, got {val}")
            
            f.write(f"{result[0]} {result[1]} {result[2]}\n")


def validate_results_format(results: List[List[int]]) -> bool:
    if not results:
        return False
    
    for result in results:
        if not isinstance(result, list):
            return False
        if len(result) != 3:
            return False
        for val in result:
            if val not in [0, 1]:
                return False
    
    return True

