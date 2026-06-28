import math
import numpy as np

class AtmoState:
    def __init__(self, a, rho, g):
        self.a = a  # speed of sound (m/s)
        self.rho = rho  # air density (kg/m^3)
        self.g = g  # gravitational acceleration (m/s^2)

def Atmo_get(h):
    h = float(np.asarray(h).squeeze())

    Ro0 = 1.225  # kg/m^3
    P0 = 101325  # Pa
    T0 = 288.15  # K
    Re = 6356.766  # km
    g0 = 9.8  # m/s^2

    # Convert altitude to kilometers and apply geopotential altitude correction.
    h = abs(h) / 1000  # km
    H = h / (1 + h / Re)
    g = g0 * (Re / (Re + h)) ** 2

    T = 0
    P = 0
    rho = 0

    if h <= 11.0191:
        W = 1 - H / 44.3308
        T = T0 * W
        P = P0 * W ** 5.2559
        rho = Ro0 * W ** 4.2559
    elif h <= 20.0631:
        W = math.exp((14.9647 - H) / 6.3416)
        T = 216.65
        P = P0 * W * 0.11953
        rho = Ro0 * W * 0.15898
    elif h <= 32.1619:
        W = 1 + (H - 24.9021) / 221.552
        T = 221.552 * W
        P = P0 * (2.5158 / 100) * W ** -34.1629
        rho = Ro0 * (3.2722 / 100) * W ** -35.1629
    elif h <= 47.3501:
        W = 1 + (H - 39.7499) / 89.4107
        T = 250.350 * W
        P = P0 * (2.8338 / 1000) * W ** -12.2011
        rho = Ro0 * (3.2618 / 1000) * W ** -13.2011
    elif h <= 51.4125:
        W = math.exp((48.6252 - H) / 7.9223)
        T = 270.650
        P = P0 * (8.9155 / 10000) * W
        rho = Ro0 * (9.4920 / 10000) * W
    elif h <= 71.8020:
        W = 1 - (H - 59.4390) / 88.2218
        T = 247.021 * W
        P = P0 * (2.1671 / 10000) * W ** 12.2011
        rho = Ro0 * (2.5280 / 10000) * W ** 11.2011
    elif h <= 86.0:
        W = 1 - (H - 78.0303) / 100.295
        T = 200.590 * W
        P = P0 * (1.2274 / 100000) * W ** 17.0816
        rho = Ro0 * (1.7632 / 100000) * W ** 16.0816
    else:  # h > 86
        W = math.exp((87.2848 - H) / 5.47)
        T = 186.870
        P = P0 * ((2.2730 + 1.042 / 1000 * H) / 1000000) * W
        rho = Ro0 * (3.6411 / 1000000) * W

    a = 20.0468 * math.sqrt(T)

    return AtmoState(a, rho, g)

if __name__ == "__main__":
    h = 70000
    result = Atmo_get(h)
    print("Atmo:", result.rho)
