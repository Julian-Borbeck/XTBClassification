import numpy as np

def radial_ranker(radius: np.array, angle: np.array = None, element: np.array = None):
    
    r0 = -1 # Radius with peak of the normal distribution of positive labels (positions with uncertainty)
    sigma = 0.4 # Broadness of peak, outside is predicted as negative, inside as positive

    if(angle is None):
        return np.exp(-((r - r0)**2) / (2 * sigma**2)) #No angle

    # TODO: Investigate Gaussian Behavior of element specific angles

    match element:
        case "C":
            return None
        case "H":
            return None
        case "Br":
            return None
        case "Cl":
            return None
        case "I":
            return None
        case _:
            return np.exp(-((r - r0)**2) / (2 * sigma**2)) #No angle

def radial_selector(radius: np.array, n: int = None, threshhold: float = None, angle: np.array = None, element: np.array = None):

    ranking = radial_ranker(radius, angle, element)

    if(n is not None):
        return np.argpartition(ranking, -n)[-n:]

    if(threshhold is not None):
        return np.where(ranking > threshold)[0]
    
    else:
        raise ValueError('Either n or threshhold need to be set')