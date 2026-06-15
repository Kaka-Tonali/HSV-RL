from __future__ import annotations

import torch


def batched_atmosphere(altitude_m: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    h = torch.abs(altitude_m) / 1000.0
    ro0 = 1.225
    p0 = 101325.0
    t0 = 288.15
    re = 6356.766
    g0 = 9.8

    h_geo = h / (1.0 + h / re)
    g = g0 * (re / (re + h)).pow(2)

    w1 = 1.0 - h_geo / 44.3308
    t1 = t0 * w1
    rho1 = ro0 * w1.pow(4.2559)

    w2 = torch.exp((14.9647 - h_geo) / 6.3416)
    t2 = torch.full_like(h, 216.65)
    rho2 = ro0 * w2 * 0.15898

    w3 = 1.0 + (h_geo - 24.9021) / 221.552
    t3 = 221.552 * w3
    rho3 = ro0 * (3.2722 / 100.0) * w3.pow(-35.1629)

    w4 = 1.0 + (h_geo - 39.7499) / 89.4107
    t4 = 250.350 * w4
    rho4 = ro0 * (3.2618 / 1000.0) * w4.pow(-13.2011)

    w5 = torch.exp((48.6252 - h_geo) / 7.9223)
    t5 = torch.full_like(h, 270.650)
    rho5 = ro0 * (9.4920 / 10000.0) * w5

    w6 = 1.0 - (h_geo - 59.4390) / 88.2218
    t6 = 247.021 * w6
    rho6 = ro0 * (2.5280 / 10000.0) * w6.pow(11.2011)

    w7 = 1.0 - (h_geo - 78.0303) / 100.295
    t7 = 200.590 * w7
    rho7 = ro0 * (1.7632 / 100000.0) * w7.pow(16.0816)

    w8 = torch.exp((87.2848 - h_geo) / 5.47)
    t8 = torch.full_like(h, 186.870)
    rho8 = ro0 * (3.6411 / 1000000.0) * w8

    temp = torch.where(
        h <= 11.0191,
        t1,
        torch.where(
            h <= 20.0631,
            t2,
            torch.where(
                h <= 32.1619,
                t3,
                torch.where(
                    h <= 47.3501,
                    t4,
                    torch.where(h <= 51.4125, t5, torch.where(h <= 71.8020, t6, torch.where(h <= 86.0, t7, t8))),
                ),
            ),
        ),
    )
    rho = torch.where(
        h <= 11.0191,
        rho1,
        torch.where(
            h <= 20.0631,
            rho2,
            torch.where(
                h <= 32.1619,
                rho3,
                torch.where(
                    h <= 47.3501,
                    rho4,
                    torch.where(h <= 51.4125, rho5, torch.where(h <= 71.8020, rho6, torch.where(h <= 86.0, rho7, rho8))),
                ),
            ),
        ),
    )
    sound_speed = 20.0468 * torch.sqrt(torch.clamp(temp, min=1.0e-9))
    return sound_speed, rho, g
