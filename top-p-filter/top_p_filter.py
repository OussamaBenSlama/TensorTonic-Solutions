import numpy as np


def top_p_filter(probs: np.ndarray, p: float) -> np.ndarray:
    """Filter a 1D probability distribution with nucleus (top-p) sampling and renormalize."""
    # implement top-p filtering preserving original token order
    
    probs = [[probs[i] , i] for i in range(len(probs))]
    probs = sorted(probs, reverse=True)
    result = []

    curr = 0
    for i in range(len(probs)) :
        if result is [] :
            result.append([probs[i][0],probs[i][1]])
            curr += probs[i][0]
        elif curr < p :
            result.append([probs[i][0],probs[i][1]])
            curr += probs[i][0]
        else :
            break

    final = [0.0 for _ in range(len(probs))]

    for item in result:
        final[item[1]] = item[0]/curr

    return final 


