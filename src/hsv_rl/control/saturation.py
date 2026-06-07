def sat_s(s: float, limit: float) -> float:
    d = s / limit
    if abs(d) <= 1:
        return d
    if d > 1:
        return 1.0
    return -1.0


def sat_a(s: float, eta: float, limit: float) -> float:
    d = eta * s / limit
    if d > 1:
        return 1.0
    if d < -1:
        return -1.0
    return d
