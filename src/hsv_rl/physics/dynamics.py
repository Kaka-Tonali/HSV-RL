import numpy as np
from math import cos, sin, tan

from hsv_rl.physics.atmosphere import Atmo_get
from hsv_rl.physics.aerodynamics import coefficients_six_dof_fand_m

def Vehicle_State_Update(Vehicle_State, Controller_State, Vehicle_Para, dt: float = 0.001):
    """
    Update the vehicle state for the control-allocation dynamics path.

    The update uses the final control-surface deflections and actual moments
    from the controller state.
    """
    V = Vehicle_State.V
    Alpha = Vehicle_State.Alpha  # in radians
    Beta = Vehicle_State.Beta    # in radians
    Mu = Vehicle_State.Mu        # in radians
    Gamma = Vehicle_State.Gamma  # in radians
    Chi = Vehicle_State.Chi      # in radians
    p = Vehicle_State.p          # in rad/s
    q = Vehicle_State.q          # in rad/s
    r = Vehicle_State.r          # in rad/s
    Z = Vehicle_State.Z
    
    Mass = Vehicle_Para.Mass
    Jx = Vehicle_Para.Jx
    Jy = Vehicle_Para.Jy
    Jz = Vehicle_Para.Jz
    S = Vehicle_Para.S

    # Final control-surface commands in degrees and actual applied moments.
    delta_e_deg = Controller_State.delta_e_deg
    delta_a_deg = Controller_State.delta_a_deg
    delta_r_deg = Controller_State.delta_r_deg
    M_actual = Controller_State.Err[:, 1]

    rad = 57.2958
    h = float(dt)

    Atmo = Atmo_get(Z)
    Ma = V / Atmo.a if Atmo.a != 0 else 0
    rho = Atmo.rho
    g = Atmo.g
    q_dynamic = 0.5 * rho * V**2
    
    alpha_deg = Alpha * rad
    
    # Surface deflections are stored in degrees but the aerodynamic model takes radians.
    delta_e_rad = np.deg2rad(delta_e_deg)
    delta_a_rad = np.deg2rad(delta_a_deg) 
    delta_r_rad = np.deg2rad(delta_r_deg)
    
    aero_coeffs = coefficients_six_dof_fand_m(
        Ma, Alpha, Beta, delta_e_rad, delta_a_rad, delta_r_rad, 
        Vehicle_Para.c_chord, Vehicle_Para.b_span, V, p, q, r
    )
    
    CD_total = aero_coeffs[0]
    CL_total = aero_coeffs[1] 
    CY_total = aero_coeffs[2]

    # Aerodynamic forces in newtons.
    F_D = CD_total * q_dynamic * S
    F_L = CL_total * q_dynamic * S
    F_Y = CY_total * q_dynamic * S

    M_X, M_Y, M_Z = M_actual[0], M_actual[1], M_actual[2]

    # Dynamics and kinematics with zero-division guards.
    d_V = (-F_D - Mass * g * sin(Gamma)) / Mass
    d_Gamma = (F_L * cos(Mu) - F_Y * sin(Mu) - Mass * g * cos(Gamma)) / (Mass * V) if V != 0 else 0
    d_Chi = (F_L * sin(Mu) + F_Y * cos(Mu)) / (Mass * V * cos(Gamma)) if (V != 0 and cos(Gamma) > 1e-9) else 0
    
    # Avoid tan(Beta) blow-up when cos(Beta) is near zero.
    if abs(cos(Beta)) < 1e-9:
        tan_beta_val = 1e9 * np.sign(Beta)
    else:
        tan_beta_val = tan(Beta)

    d_Alpha = q - tan_beta_val * (p * cos(Alpha) + r * sin(Alpha)) + \
              (-F_L + Mass * g * cos(Gamma) * cos(Mu)) / (Mass * V * cos(Beta)) if (V != 0 and abs(cos(Beta)) > 1e-9) else q
    
    d_Beta = p * sin(Alpha) - r * cos(Alpha) + \
             (F_Y + Mass * g * cos(Gamma) * sin(Mu)) / (Mass * V) if V != 0 else p * sin(Alpha) - r * cos(Alpha)
    
    d_Mu = (p * cos(Alpha) + r * sin(Alpha)) / cos(Beta) if abs(cos(Beta)) > 1e-9 else (p * cos(Alpha) + r * sin(Alpha)) * 1e9 * np.sign(Beta)
    
    d_p = (M_X + (Jy - Jz) * q * r) / Jx
    d_q = (M_Y + (Jz - Jx) * p * r) / Jy
    d_r = (M_Z + (Jx - Jy) * p * q) / Jz

    Vehicle_State.Time += h
    Vehicle_State.V += d_V * h
    Vehicle_State.Alpha += d_Alpha * h
    Vehicle_State.Beta += d_Beta * h
    Vehicle_State.Mu += d_Mu * h
    Vehicle_State.Gamma += d_Gamma * h
    Vehicle_State.Chi += d_Chi * h
    Vehicle_State.p += d_p * h
    Vehicle_State.q += d_q * h
    Vehicle_State.r += d_r * h
    Vehicle_State.X += Vehicle_State.V * cos(Chi) * cos(Gamma) * h
    Vehicle_State.Y += Vehicle_State.V * sin(Chi) * cos(Gamma) * h
    Vehicle_State.Z += -Vehicle_State.V * sin(Gamma) * h
    
    Vehicle_State.Ma = Ma
    Vehicle_State.rho = rho

    return Vehicle_State


def step_dynamics(vehicle_state, controller_state, vehicle_params, dt: float = 0.001):
    return Vehicle_State_Update(vehicle_state, controller_state, vehicle_params, dt=dt)
