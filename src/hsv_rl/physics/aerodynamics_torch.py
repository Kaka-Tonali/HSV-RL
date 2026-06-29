from __future__ import annotations

import math

import torch


def coefficients_six_dof_fand_m_torch(
    mach: torch.Tensor,
    alpha_rad: torch.Tensor,
    beta_rad: torch.Tensor,
    delta_e_rad: torch.Tensor,
    delta_a_rad: torch.Tensor,
    delta_r_rad: torch.Tensor,
    c: float,
    b: float,
    vel: torch.Tensor,
    omega_x_rad: torch.Tensor,
    omega_y_rad: torch.Tensor,
    omega_z_rad: torch.Tensor,
) -> torch.Tensor:
    """Torch batch version of the high-Mach HSV aerodynamic polynomial.

    The current training scenarios start around Mach 15 and terminate outside the
    hypersonic envelope, so this backend keeps the hot path on torch tensors and
    uses the Mach >= 4 polynomial across the active training envelope.
    """

    alpha = alpha_rad * (180.0 / math.pi)
    le = delta_e_rad * (180.0 / math.pi)
    re = delta_a_rad * (180.0 / math.pi)
    rud = delta_r_rad * (180.0 / math.pi)
    vel_safe = torch.clamp(vel, min=1.0e-6)

    cl0 = (
        -8.19e-02
        + 4.70e-02 * mach
        + 1.86e-02 * alpha
        - 4.73e-04 * (alpha * mach)
        - 9.19e-03 * mach.pow(2)
        - 1.52e-04 * alpha.pow(2)
        + 5.99e-07 * (alpha * mach).pow(2)
        + 7.74e-04 * mach.pow(3)
        + 4.08e-06 * alpha.pow(3)
        - 2.93e-05 * mach.pow(4)
        - 3.91e-07 * alpha.pow(4)
        + 4.12e-07 * mach.pow(5)
        + 1.30e-08 * alpha.pow(5)
    )
    cl_e = (
        -1.45e-05
        + 1.01e-04 * alpha
        + 7.10e-06 * mach
        - 4.14e-04 * le
        - 3.51e-06 * (alpha * le)
        + 4.70e-06 * (alpha * mach)
        + 8.72e-06 * (mach * le)
        - 1.70e-07 * (alpha * mach) * le
    )
    cl_a = (
        -1.45e-05
        + 1.01e-04 * alpha
        + 7.10e-06 * mach
        - 4.14e-04 * re
        - 3.51e-06 * (alpha * re)
        + 4.70e-06 * (alpha * mach)
        + 8.72e-06 * (mach * re)
        - 1.70e-07 * (alpha * mach) * re
    )

    cd0 = (
        8.717e-02
        - 3.307e-02 * mach
        + 3.179e-03 * alpha
        - 1.250e-04 * (alpha * mach)
        + 5.036e-03 * mach.pow(2)
        - 1.100e-03 * alpha.pow(2)
        + 1.405e-07 * (alpha * mach).pow(2)
        - 3.658e-04 * mach.pow(3)
        + 3.175e-04 * alpha.pow(3)
        + 1.274e-05 * mach.pow(4)
        - 2.985e-05 * alpha.pow(4)
        - 1.705e-07 * mach.pow(5)
        + 9.766e-07 * alpha.pow(5)
    )
    cd_e = (
        4.5548e-004
        + 2.5411e-005 * alpha
        - 1.1436e-004 * mach
        - 3.6417e-005 * le
        - 5.3015e-007 * ((alpha * mach) * le)
        + 3.2187e-006 * alpha.pow(2)
        + 3.0140e-006 * mach.pow(2)
        + 6.9629e-006 * le.pow(2)
        + 2.1026e-012 * (alpha * mach * le).pow(2)
    )
    cd_a = (
        4.5548e-004
        + 2.5411e-005 * alpha
        - 1.1436e-004 * mach
        - 3.6417e-005 * re
        - 5.3015e-007 * ((alpha * mach) * re)
        + 3.2187e-006 * alpha.pow(2)
        + 3.0140e-006 * mach.pow(2)
        + 6.9629e-006 * re.pow(2)
        + 2.1026e-012 * (alpha * mach * re).pow(2)
    )
    cd_r = (
        7.50e-04
        - 2.29e-05 * alpha
        - 9.69e-05 * mach
        - 1.83e-06 * rud
        + 9.13e-09 * (alpha * mach) * rud
        + 8.76e-07 * alpha.pow(2)
        + 2.70e-06 * mach.pow(2)
        + 1.97e-06 * rud.pow(2)
        - 1.77e-11 * (alpha * mach * rud).pow(2)
    )

    cy0 = (
        -2.9253e-001 * mach
        + 2.8803e-003 * alpha
        - 2.8943e-004 * (alpha * mach)
        + 5.4822e-002 * mach.pow(2)
        + 7.3535e-004 * alpha.pow(2)
        - 4.6490e-009 * (alpha * mach * mach).pow(2)
        - 2.0675e-008 * (alpha * alpha * mach).pow(2)
        + 4.6205e-006 * (alpha * mach).pow(2)
        + 2.6144e-011 * (alpha * mach).pow(4)
        - 4.3203e-003 * mach.pow(3)
        - 3.7405e-004 * alpha.pow(3)
        + 1.5495e-004 * mach.pow(4)
        + 2.8183e-005 * alpha.pow(4)
        - 2.0829e-006 * mach.pow(5)
        - 5.2083e-007 * alpha.pow(5)
    )
    cy_e = -(
        -1.02e-06
        - 1.12e-07 * alpha
        + 4.48e-07 * mach
        + 2.27e-07 * le
        + 4.11e-09 * (alpha * mach) * le
        + 2.82e-09 * alpha.pow(2)
        - 2.36e-08 * mach.pow(2)
        - 5.04e-08 * le.pow(2)
        + 4.50e-14 * (alpha * mach * le).pow(2)
    )
    cy_a = (
        -1.02e-06
        - 1.12e-07 * alpha
        + 4.48e-07 * mach
        + 2.27e-07 * re
        + 4.11e-09 * (alpha * mach) * re
        + 2.82e-09 * alpha.pow(2)
        - 2.36e-08 * mach.pow(2)
        - 5.04e-08 * re.pow(2)
        + 4.50e-14 * (alpha * mach * re).pow(2)
    )
    cy_r = (
        -1.43e-18
        + 4.86e-20 * alpha
        + 1.86e-19 * mach
        + 3.84e-04 * rud
        - 1.17e-05 * (alpha * rud)
        - 1.07e-05 * (mach * rud)
        + 2.60e-07 * (alpha * mach) * rud
    )

    mlb = (
        -1.402e-01
        + 3.326e-02 * mach
        - 7.590e-04 * alpha
        + 8.596e-06 * (alpha * mach)
        - 3.794e-03 * mach.pow(2)
        + 2.354e-06 * alpha.pow(2)
        - 1.044e-08 * (alpha * mach).pow(2)
        + 2.219e-04 * mach.pow(3)
        - 8.964e-18 * alpha.pow(3)
        - 6.462e-06 * mach.pow(4)
        + 3.803e-19 * alpha.pow(4)
        + 7.419e-08 * mach.pow(5)
        - 3.353e-21 * alpha.pow(5)
    )
    ml_a = (
        3.570e-04
        - 9.569e-05 * alpha
        - 3.598e-05 * mach
        + 1.170e-04 * re
        + 2.794e-08 * (alpha * mach) * re
        + 4.950e-06 * alpha.pow(2)
        + 1.411e-06 * mach.pow(2)
        - 1.160e-06 * re.pow(2)
        - 4.641e-11 * (alpha * mach * re).pow(2)
    )
    ml_e = -(
        3.570e-04
        - 9.569e-05 * alpha
        - 3.598e-05 * mach
        + 1.170e-04 * le
        + 2.794e-08 * (alpha * mach) * le
        + 4.950e-06 * alpha.pow(2)
        + 1.411e-06 * mach.pow(2)
        - 1.160e-06 * le.pow(2)
        - 4.641e-11 * (alpha * mach * le).pow(2)
    )
    ml_r = (
        -5.0103e-19
        + 6.2723e-20 * alpha
        + 2.3418e-20 * mach
        + 0.00011441 * rud
        - 2.6824e-06 * (alpha * rud)
        - 3.4201e-21 * (alpha * mach)
        - 3.5496e-06 * (mach * rud)
        + 5.5547e-08 * (alpha * mach) * rud
    )
    mll_r = (
        3.82e-01
        - 1.06e-01 * mach
        + 1.94e-03 * alpha
        - 8.15e-05 * (alpha * mach)
        + 1.45e-02 * mach.pow(2)
        - 9.76e-06 * alpha.pow(2)
        + 4.49e-08 * (alpha * mach).pow(2)
        - 1.02e-03 * mach.pow(3)
        - 2.70e-07 * alpha.pow(3)
        + 3.56e-05 * mach.pow(4)
        + 3.19e-08 * alpha.pow(4)
        - 4.81e-07 * mach.pow(5)
        - 1.06e-09 * alpha.pow(5)
    )
    mll_p = (
        -2.99e-01
        + 7.47e-02 * mach
        + 1.38e-03 * alpha
        - 8.78e-05 * (alpha * mach)
        - 9.13e-03 * mach.pow(2)
        - 2.04e-04 * alpha.pow(2)
        - 1.52e-07 * (alpha * mach).pow(2)
        + 5.73e-04 * mach.pow(3)
        - 3.86e-05 * alpha.pow(3)
        - 1.79e-05 * mach.pow(4)
        + 4.21e-06 * alpha.pow(4)
        + 2.20e-07 * mach.pow(5)
        - 1.15e-07 * alpha.pow(5)
    )

    mnb = (
        6.9980e-004 * alpha
        + 5.9115e-002 * mach
        - 7.5250e-005 * (alpha * mach)
        + 2.5160e-004 * alpha.pow(2)
        - 1.4824e-002 * mach.pow(2)
        - 2.1924e-007 * (alpha * mach).pow(2)
        - 1.0777e-004 * alpha.pow(3)
        + 1.2692e-003 * mach.pow(3)
        + 1.0707e-008 * (alpha * mach).pow(3)
        + 9.4989e-006 * alpha.pow(4)
        - 4.7098e-005 * mach.pow(4)
        - 5.5472e-011 * (alpha * mach).pow(4)
        - 2.5953e-007 * alpha.pow(5)
        + 6.4284e-007 * mach.pow(5)
        + 8.5863e-014 * (alpha * mach).pow(5)
    )
    mn_e = -(
        2.10e-04
        + 1.83e-05 * alpha
        - 3.56e-05 * mach
        - 1.30e-05 * le
        - 8.93e-08 * (alpha * mach) * le
        - 6.39e-07 * alpha.pow(2)
        + 8.16e-07 * mach.pow(2)
        + 1.97e-06 * le.pow(2)
        + 1.41e-11 * (alpha * mach * le).pow(2)
    )
    mn_a = (
        2.10e-04
        + 1.83e-05 * alpha
        - 3.56e-05 * mach
        - 1.30e-05 * re
        - 8.93e-08 * (alpha * mach) * re
        - 6.39e-07 * alpha.pow(2)
        + 8.16e-07 * mach.pow(2)
        + 1.97e-06 * re.pow(2)
        + 1.41e-11 * (alpha * mach * re).pow(2)
    )
    mn_r = (
        2.85e-18
        - 3.59e-19 * alpha
        - 1.26e-19 * mach
        - 5.28e-04 * rud
        + 1.39e-05 * (alpha * rud)
        + 1.57e-20 * (alpha * mach)
        + 1.65e-05 * (mach * rud)
        - 3.13e-07 * (alpha * mach) * rud
    )
    mnp = (
        3.68e-01
        - 9.79e-02 * mach
        + 7.61e-16 * alpha
        + 1.24e-02 * mach.pow(2)
        - 4.64e-16 * alpha.pow(2)
        - 8.05e-04 * mach.pow(3)
        + 1.01e-16 * alpha.pow(3)
        + 2.57e-05 * mach.pow(4)
        - 9.18e-18 * alpha.pow(4)
        - 3.20e-07 * mach.pow(5)
        + 2.96e-19 * alpha.pow(5)
    )
    mnr = (
        -2.41e00
        + 5.96e-01 * mach
        - 2.74e-03 * alpha
        + 2.09e-04 * (alpha * mach)
        - 7.57e-02 * mach.pow(2)
        + 1.15e-03 * alpha.pow(2)
        - 6.53e-08 * (alpha * mach).pow(2)
        + 4.90e-03 * mach.pow(3)
        - 3.87e-04 * alpha.pow(3)
        - 1.57e-04 * mach.pow(4)
        + 3.60e-05 * alpha.pow(4)
        + 1.96e-06 * mach.pow(5)
        - 1.18e-06 * alpha.pow(5)
    )

    mm0 = (
        -2.192e-02
        + 7.739e-03 * mach
        - 2.260e-03 * alpha
        + 1.808e-04 * (alpha * mach)
        - 8.849e-04 * mach.pow(2)
        + 2.616e-04 * alpha.pow(2)
        - 2.880e-07 * (alpha * mach).pow(2)
        + 4.617e-05 * mach.pow(3)
        - 7.887e-05 * alpha.pow(3)
        - 1.143e-06 * mach.pow(4)
        + 8.288e-06 * alpha.pow(4)
        + 1.082e-08 * mach.pow(5)
        - 2.789e-07 * alpha.pow(5)
    )
    mm_a = (
        -5.67e-05
        - 6.59e-05 * alpha
        - 1.51e-06 * mach
        + 2.89e-04 * re
        + 4.48e-06 * (alpha * re)
        - 4.46e-06 * (alpha * mach)
        - 5.87e-06 * (mach * re)
        + 9.72e-08 * (alpha * mach) * re
    )
    mm_e = (
        -5.67e-05
        - 6.59e-05 * alpha
        - 1.51e-06 * mach
        + 2.89e-04 * le
        + 4.48e-06 * (alpha * le)
        - 4.46e-06 * (alpha * mach)
        - 5.87e-06 * (mach * le)
        + 9.72e-08 * (alpha * mach) * le
    )
    mm_r = (
        -2.79e-05 * alpha
        - 5.89e-08 * alpha.pow(2)
        + 1.58e-03 * mach.pow(2)
        + 6.42e-08 * alpha.pow(3)
        - 6.69e-04 * mach.pow(3)
        - 2.10e-08 * alpha.pow(4)
        + 1.05e-04 * mach.pow(4)
        + 1.43e-07 * rud.pow(4)
        + 3.14e-09 * alpha.pow(5)
        - 7.74e-06 * mach.pow(5)
        - 4.77e-22 * rud.pow(5)
        - 2.18e-10 * alpha.pow(6)
        + 2.70e-07 * mach.pow(6)
        - 3.38e-10 * rud.pow(6)
        + 5.74e-12 * alpha.pow(7)
        - 3.58e-09 * mach.pow(7)
        + 2.63e-24 * rud.pow(7)
    )
    mm_q = (
        -1.36e00
        + 3.86e-01 * mach
        + 7.85e-04 * alpha
        + 1.40e-04 * (alpha * mach)
        - 5.42e-02 * mach.pow(2)
        + 2.36e-03 * alpha.pow(2)
        - 1.95e-06 * (alpha * mach).pow(2)
        + 3.80e-03 * mach.pow(3)
        - 1.48e-03 * alpha.pow(3)
        - 1.30e-04 * mach.pow(4)
        + 1.69e-04 * alpha.pow(4)
        + 1.71e-06 * mach.pow(5)
        - 5.93e-06 * alpha.pow(5)
    )

    cd = cd0 + cd_e + cd_a + cd_r
    cl = cl0 + cl_e + cl_a
    cy = cy0 * beta_rad + cy_e + cy_a + cy_r
    ml = mlb * beta_rad + ml_e + ml_a + ml_r + (mll_p * omega_x_rad + mll_r * omega_z_rad) * b / (2.0 * vel_safe)
    mn = mnb * beta_rad + mn_e + mn_a + mn_r + (mnp * omega_x_rad + mnr * omega_z_rad) * b / (2.0 * vel_safe)
    mm = mm0 + mm_e + mm_a + mm_r + mm_q * omega_y_rad * c / (2.0 * vel_safe)

    coeffs = torch.stack((cd, cl, cy, ml, mm, mn), dim=-1)
    return torch.nan_to_num(coeffs, nan=0.0, posinf=1.0e12, neginf=-1.0e12)
