import numpy as np

def coefficients_six_dof_fand_m(mach, alpha_rad, beta_rad, delta_e_rad, delta_a_rad, delta_r_rad, c, b, vel, omega_x_rad, omega_y_rad, omega_z_rad):
    """
    Compute six-degree-of-freedom aerodynamic force and moment coefficients.

    Unit notes:
    - mach: Mach number (dimensionless)
    - alpha_rad: angle of attack (rad); converted to degrees for polynomial evaluation
    - beta_rad: sideslip angle (rad)
    - delta_e_rad, delta_a_rad, delta_r_rad: control-surface deflections (rad)
    - c, b: reference chord and wingspan (m)
    - vel: airspeed (m/s)
    - omega_x_rad, omega_y_rad, omega_z_rad: body rates (rad/s)

    Args:
        mach (float): Mach number.
        alpha_rad (float): Angle of attack in radians.
        beta_rad (float): Sideslip angle in radians.
        delta_e_rad (float): Elevator deflection in radians.
        delta_a_rad (float): Aileron deflection in radians.
        delta_r_rad (float): Rudder deflection in radians.
        c (float): Mean aerodynamic chord in meters.
        b (float): Wingspan in meters.
        vel (float): Airspeed in meters per second.
        omega_x_rad (float): Roll rate in radians per second.
        omega_y_rad (float): Pitch rate in radians per second.
        omega_z_rad (float): Yaw rate in radians per second.

    Returns:
        np.ndarray: Six aerodynamic coefficients [CD, CL, CY, ml, mm, mn].
    """
    
    # The polynomial model expects angular inputs in degrees.
    alpha = np.rad2deg(alpha_rad)
    le = np.rad2deg(delta_e_rad)
    re = np.rad2deg(delta_a_rad)
    rud = np.rad2deg(delta_r_rad)
    
    # if not (0 <= mach <= 30):
    #     raise ValueError("Mach number is out of the valid range [0, 30]")

    # Select the aerodynamic coefficient model by Mach number.
    if mach <= 1.25:
        cl0 = -5.2491e-004 + alpha * 1.5746e-002 + (alpha * mach) * 6.0213e-03\
        - 3.4437e-004 * (alpha**2) + (alpha * mach)**2 * 1.4471E-04\
        - 5.1952E-05 * (alpha**3) + 3.4771E-05 * (alpha**4)\
        + 2.7717E-03 * (mach**4) - 2.3034E-06 * (alpha**5)
        
        cl_e = -5.119E-04 + 1.000E-03 * alpha - 1.406E-04 * (alpha * le)\
        + 1.313E-03 * (alpha * mach) - 8.584E-04 * (mach * le)\
        + 8.879E-05 * (alpha * mach) * le - 1.604E-04 * (mach**2)\
        - 3.477E-04 * (alpha**2) - 9.788E-05 * (alpha * mach)**2\
        - 1.703E-06 * (le * mach)**2 + 2.532E-05 * (alpha**3)\
        - 3.727E-05 * (le**3) + 1.781E-07 * (le**2)\
        + 7.912E-07 * (alpha * mach * le)**2 + 2.465E-08 * (alpha * le)**2\
        - 9.788E-05 * (alpha * mach)**2 - 5.942E-09 * (alpha * mach * le)**3\
        - 7.377E-08 * (alpha**4) + 2.672E-08 * (le**4)\
        - 1.610E-11 * (alpha * mach * le)**4 - 3.273E-08 * (alpha**5)\
        + 7.624E-08 * (le**5) + 1.388E-13 * (alpha * mach * le)**5
        
        cl_a = -5.119E-04 + 1.000E-03 * alpha - 1.406E-04 * (alpha * re)\
        + 1.313E-03 * (alpha * mach) - 8.584E-04 * (mach * re)\
        + 8.879E-05 * (alpha * mach) * re - 1.604E-04 * (mach**2)\
        - 3.477E-04 * (alpha**2) - 9.788E-05 * (alpha * mach)**2\
        - 1.703E-06 * (re * mach)**2 + 2.532E-05 * (alpha**3)\
        - 3.727E-05 * (re**3) + 1.781E-07 * (re**2)\
        + 7.912E-07 * (alpha * mach * re)**2 + 2.465E-08 * (alpha * re)**2\
        - 9.788E-05 * (alpha * mach)**2 - 5.942E-09 * (alpha * mach * re)**3\
        - 7.377E-08 * (alpha**4) + 2.672E-08 * (re**4)\
        - 1.610E-11 * (alpha * mach * re)**4 - 3.273E-08 * (alpha**5)\
        + 7.624E-08 * (re**5) + 1.388E-13 * (alpha * mach * re)**5
        
        cd0 = +1.1457e-002 + cl0 * (-2.4645e-002) + mach * (0)\
        + (cl0 * mach) * (4.9698e-002) + (cl0**2) * (-1.9112e+000)\
        + (mach**2) * (0) + (cl0 * mach)**2 * (3.5404e+000)\
        + (cl0**3) * (4.4334e+001) + (mach**3) * (0)\
        + (cl0 * mach)**3 * (-7.0367e+001)\
        + (cl0**4) * (-2.3841e+002) + (mach**4) * (0)\
        + (cl0 * mach)**4 * (4.1750e+002) + (cl0**5) * (4.1734e+002)\
        + (mach**5) * (5.4910e-002)\
        + (cl0 * mach)**5 * (-7.9055e+002)
        
        cd_e = -5.184e-04 + 1.100e-03 * alpha + 3.38e-07 * (alpha * le)\
        - 1.36e-03 * (alpha * mach) - 2.79e-04 * (mach * le)\
        - 1.53e-04 * (alpha * mach) * le + 1.29e-03 * (mach**2)\
        - 1.02e-04 * (alpha**2) + 9.39E-08 * (le**2)\
        - 5.69E-07 * (alpha * mach * le)**2 + 4.14E-07 * (alpha * le)**2\
        + 1.81E-04 * (alpha * mach)**2 - 1.68E-05 * (mach * le)**2\
        - 1.84E-06 * (le**3) + 6.40E-08 * (alpha**4) + 5.76E-08 * (le**4)\
        + 5.71E-09 * (le**5) - 8.93E-15 * (alpha * mach * le)**5\
        - 7.58E-12 * (alpha * mach * le)**4 - 3.94E-10 * (alpha * mach * le)**3
        
        cd_a = -5.184e-04 + 1.100e-03 * alpha + 3.38e-07 * (alpha * re)\
        - 1.36e-03 * (alpha * mach) - 2.79e-04 * (mach * re)\
        - 1.53e-04 * (alpha * mach) * re + 1.29e-03 * (mach**2)\
        - 1.02e-04 * (alpha**2) + 9.39E-08 * (re**2)\
        - 5.69E-07 * (alpha * mach * re)**2 + 4.14E-07 * (alpha * re)**2\
        + 1.81E-04 * (alpha * mach)**2 - 1.68E-05 * (mach * re)**2\
        - 1.84E-06 * (re**3) + 6.40E-08 * (alpha**4) + 5.76E-08 * (re**4)\
        + 5.71E-09 * (re**5) - 8.93E-15 * (alpha * mach * re)**5\
        - 7.58E-12 * (alpha * mach * re)**4 - 3.94E-10 * (alpha * mach * re)**3
        
        cd_r = +2.47E-04 - 1.93E-04 * alpha + 7.27E-05 * (alpha * mach)\
        + 4.73E-05 * (mach**2) + 1.50E-05 * (alpha**2) + 5.03E-06 * (rud**2)\
        - 1.30E-07 * (alpha * mach * rud)**2 - 3.50E-08 * (alpha * rud)**2\
        - 1.68E-06 * (alpha * mach)**2 + 4.53E-06 * (mach * rud)**2\
        - 1.98E-11 * (alpha**3) - 2.63E-08 * (alpha**4) + 7.54E-09 * (rud**4)\
        + 3.12E-12 * (alpha * mach * rud)**4
        
        cy0 = -4.750E-01 - 5.000E-02 * mach
        
        cy_e = -(-1.845E-04 * mach - 2.13E-07 * (alpha * le)\
        + 3.740E-05 * (alpha * mach) + 1.990E-05 * (mach * le)\
        + 6.17E-08 * (alpha * mach) * le + 3.39E-06 * (alpha**2)\
        + 1.37E-07 * (le**2) - 2.14E-06 * (alpha * mach)**2 - 1.11E-06 * (alpha**3)\
        - 3.40E-07 * (le**3) + 1.09E-07 * (alpha**4)\
        + 3.53E-09 * (alpha * mach * le)**2 - 2.66E-09 * (alpha * le)**2\
        + 3.92E-08 * (mach * le)**2 + 5.42E-11 * (alpha * mach * le)**3\
        - 4.73E-10 * (le**4) + 7.35E-14 * (alpha * mach * le)**4\
        - 3.45E-09 * (alpha**5) + 6.53E-10 * (le**5)\
        - 1.11E-15 * (alpha * mach * le)**5)
        
        cy_a = -1.845E-04 * mach - 2.13E-07 * (alpha * re)\
        + 3.740E-05 * (alpha * mach) + 1.990E-05 * (mach * re)\
        + 6.17E-08 * (alpha * mach) * re + 3.39E-06 * (alpha**2)\
        + 1.37E-07 * (re**2) - 2.14E-06 * (alpha * mach)**2 - 1.11E-06 * (alpha**3)\
        - 3.40E-07 * (re**3) + 1.09E-07 * (alpha**4)\
        + 3.53E-09 * (alpha * mach * re)**2 - 2.66E-09 * (alpha * re)**2\
        + 3.92E-08 * (mach * re)**2 + 5.42E-11 * (alpha * mach * re)**3\
        - 4.73E-10 * (re**4) + 7.35E-14 * (alpha * mach * re)**4\
        - 3.45E-09 * (alpha**5) + 6.53E-10 * (re**5)\
        - 1.11E-15 * (alpha * mach * re)**5
        
        cy_r = +2.440E-03 * rud
        
        mlb = -9.380E-02 - 1.250E-02 * mach
        
        ml_e = -(5.310E-05 - 5.272E-04 * alpha + 3.690E-05 * (alpha * le)\
        + 2.680E-05 * (alpha * mach) + 1.926E-04 * (mach * le)\
        - 8.500E-06 * (alpha * mach) * le - 4.097E-04 * (mach**2)\
        + 1.258E-04 * (alpha**2) + 3.762E-06 * (le**2)\
        - 5.302E-08 * (alpha * mach * le)**2 + 5.100E-06 * (alpha * mach)**2\
        + 2.100E-06 * (mach * le)**2 - 8.700E-06 * (alpha**3) + 8.400E-06 * (le**3)\
        + 1.153E-09 * (alpha * mach * le)**3 - 3.576E-08 * (alpha * le)**2\
        + 1.384E-08 * (alpha**4) - 1.137E-08 * (le**4)\
        + 1.011E-12 * (alpha * mach * le)**4 + 1.381E-08 * (alpha**5)\
        - 1.676E-08 * (le**5) - 2.984E-14 * (alpha * mach * le)**5)
        
        ml_a = 5.310E-05 - 5.272E-04 * alpha + 3.690E-05 * (alpha * re)\
        + 2.680E-05 * (alpha * mach) + 1.926E-04 * (mach * re)\
        - 8.500E-06 * (alpha * mach) * re - 4.097E-04 * (mach**2)\
        + 1.258E-04 * (alpha**2) + 3.762E-06 * (re**2)\
        - 5.302E-08 * (alpha * mach * re)**2 + 5.100E-06 * (alpha * mach)**2\
        + 2.100E-06 * (mach * re)**2 - 8.700E-06 * (alpha**3) + 8.400E-06 * (re**3)\
        + 1.153E-09 * (alpha * mach * re)**3 - 3.576E-08 * (alpha * re)**2\
        + 1.384E-08 * (alpha**4) - 1.137E-08 * (re**4)\
        + 1.011E-12 * (alpha * mach * re)**4 + 1.381E-08 * (alpha**5)\
        - 1.676E-08 * (re**5) - 2.984E-14 * (alpha * mach * re)**5
        
        ml_r = +7.000000E-04 * rud
        mll_r = +2.625000E-01 + 2.50E-02 * (mach)
        mll_p = -1.337500E-01 - 1.250000E-02 * (mach)
        
        mnb = +1.062E-01 + 6.250E-02 * mach
        
        mn_e = -(-2.7e-7 * (alpha * le) - 1.008E-05 * (mach * le)\
        + 3.564E-07 * (alpha * mach) * le + 1.1e-7 * (le**3) + 1.11e-07 * (le**3)\
        - 9.32E-12 * (alpha * mach * le)**3 - 1.9910e-021 * (alpha**4)\
        + 2.89E-25 * (le**4) + 1.82E-28 * (alpha * mach * le)**4\
        + 6.95E-23 * (alpha**5) - 2.2046e-010 * (le**5)\
        + 2.22E-16 * (alpha * mach * le)**5)
        
        mn_a = -2.7e-7 * (alpha * re) - 1.008E-05 * (mach * re)\
        + 3.564E-07 * (alpha * mach) * re + 1.1e-7 * (re**3) + 1.11e-07 * (re**3)\
        - 9.32E-12 * (alpha * mach * re)**3 - 1.9910e-021 * (alpha**4)\
        + 2.89E-25 * (re**4) + 1.82E-28 * (alpha * mach * re)**4\
        + 6.95E-23 * (alpha**5) - 2.2046e-010 * (re**5)\
        + 2.22E-16 * (alpha * mach * re)**5
        
        mn_r = -3.000E-03 * rud
        mnp = +1.790E-01 + 2.000E-02 * mach
        mnr = -1.2787 - 1.375e-001 * mach
        
        mm0 = +(-1.8316e-003) + cl0 * (-1.0306e-001) + mach * (0)\
        + (cl0 * mach) * (-1.8335e-001) + (cl0**2) * (-1.1839e+000)\
        + (mach**2) * (-2.8113e-03)\
        + (cl0 * mach)**2 * (-1.3362e+00) + (cl0**3) * (9.0641e+00)\
        + (mach**3) * (0) + (cl0 * mach)**3 * (2.6964e+001)\
        + (cl0**4) * (-6.3590e+01) + (mach**4) * (0)\
        + (cl0 * mach)**4 * (-8.0921e+01)\
        + (cl0**5) * (1.6885e+02) + (mach**5) * (0)\
        + (cl0 * mach)**5 * (-4.2209e+00)
        
        mm_e = +2.880000E-04 - 5.351000E-04 * alpha + 4.550000E-05 * (alpha * le)\
        + 3.379000E-04 * (alpha * mach) + 6.665E-04 * (mach * le)\
        - 2.770E-05 * (alpha * mach) * le - 6.027E-04 * (mach**2)\
        + 2.660E-05 * (alpha**2) - 1.600E-06 * (le**2)\
        - 1.000E-07 * (alpha * mach * le)**2 - 1.910E-05 * (alpha * mach)**2\
        + 2.300E-06 * (mach * le)**2 + 1.300E-05 * (alpha**3) + 1.920E-05 * (le**3)\
        + 1.90E-09 * (alpha * mach * le)**3 - 1.861200E-06 * (alpha**4)\
        - 4.69E-10 * (le**4) + 1.29E-12 * (alpha * mach * le)**4\
        + 7.29E-08 * (alpha**5) - 3.87E-08 * (le**5)\
        - 4.67E-14 * (alpha * mach * le)**5
        
        mm_a = +2.880000E-04 - 5.351000E-04 * alpha + 4.550000E-05 * (alpha * re)\
        + 3.379000E-04 * (alpha * mach) + 6.665E-04 * (mach * re)\
        - 2.770E-05 * (alpha * mach) * re - 6.027E-04 * (mach**2)\
        + 2.660E-05 * (alpha**2) - 1.600E-06 * (re**2)\
        - 1.000E-07 * (alpha * mach * re)**2 - 1.910E-05 * (alpha * mach)**2\
        + 2.300E-06 * (mach * re)**2 + 1.300E-05 * (alpha**3) + 1.920E-05 * (re**3)\
        + 1.90E-09 * (alpha * mach * re)**3 - 1.861200E-06 * (alpha**4)\
        - 4.69E-10 * (re**4) + 1.29E-12 * (alpha * mach * re)**4\
        + 7.29E-08 * (alpha**5) - 3.87E-08 * (re**5)\
        - 4.67E-14 * (alpha * mach * re)**5
        
        mm_r = -1.841E-04 + 3.5E-06 * alpha + 2.762E-04 * mach - 1.0E-07 * rud\
        - 4.0E-07 * (alpha**2) + 5.8E-06 * (rud**2)\
        + 6.482E-09 * (alpha * mach * rud)**2
        
        mm_q = -1.0313 - 3.125000E-01 * mach
    
    elif mach < 4:
        cl0 = +1.9920e-001 + mach * (2.3402e-001) + alpha * (3.8202e-002)\
        + (alpha * mach) * (-2.4626e-003) + (mach**2) * (-6.4872e-001)\
        + (alpha**2) * (-6.9523e-003)\
        + (alpha * mach * mach)**2 * (4.5735e-006)\
        + (alpha * alpha * mach)**2 * (2.1241e-007)\
        + (alpha * mach)**2 * (-1.0521e-004)\
        + (alpha * mach)**4 * (-9.5825e-009)\
        + (mach**3) * (3.9121e-001)\
        + (alpha**3) * (1.0295e-003) + (mach**4) * (-9.1356e-002)\
        + (alpha**4) * (-5.7398e-005) + (mach**5) * (7.4089e-003)\
        + (alpha**5) * (1.0934e-006)
        
        cl_e = +(0) * 1 + mach * (0) + alpha * (0) + le * (0)\
        + (alpha * le) * (-3.3093e-005) + (alpha * mach) * (0)\
        + (mach * le) * (-1.4287e-004)\
        + ((alpha * mach) * le) * (6.1071e-006)\
        + (mach**2) * (0) + (alpha**2) * (0) + (le**2) * (2.7242e-004)\
        + (alpha * mach * le)**2 * (-9.1890e-008)\
        + (alpha * le)**2 * (3.4060e-007)\
        + (alpha * mach)**2 * (-6.5093e-006)\
        + (mach * le)**2 * (-6.3863e-006)\
        + (mach**3) * (0) + (alpha**3) * (1.4092e-004)\
        + (le**3) * (3.8067e-006)\
        + (alpha * mach * le)**3 * (2.3165e-011)\
        + (mach**4) * (-1.0680e-003)\
        + (alpha**4) * (-2.1893e-005) + (le**4) * (-3.7716e-007)\
        + (alpha * mach * le)**4 * (7.9006e-014)\
        + (mach**5) * (2.6056e-004)\
        + (alpha**5) * (9.2099e-007) + (le**5) * (-8.5345e-009)\
        + (alpha * mach * le)**5 * (-2.5698e-017)
        
        cl_a = +(0) * 1 + mach * (0) + alpha * (0) + re * (0)\
        + (alpha * re) * (-3.3093e-005) + (alpha * mach) * (0)\
        + (mach * re) * (-1.4287e-004)\
        + ((alpha * mach) * re) * (6.1071e-006)\
        + (mach**2) * (0) + (alpha**2) * (0) + (re**2) * (2.7242e-004)\
        + (alpha * mach * re)**2 * (-9.1890e-008)\
        + (alpha * re)**2 * (3.4060e-007)\
        + (alpha * mach)**2 * (-6.5093e-006)\
        + (mach * re)**2 * (-6.3863e-006)\
        + (mach**3) * (0) + (alpha**3) * (1.4092e-004)\
        + (re**3) * (3.8067e-006)\
        + (alpha * mach * re)**3 * (2.3165e-011)\
        + (mach**4) * (-1.0680e-003)\
        + (alpha**4) * (-2.1893e-005) + (re**4) * (-3.7716e-007)\
        + (alpha * mach * re)**4 * (7.9006e-014)\
        + (mach**5) * (2.6056e-004)\
        + (alpha**5) * (9.2099e-007) + (re**5) * (-8.5345e-009)\
        + (alpha * mach * re)**5 * (-2.5698e-017)
        
        cd0 = +(-8.2073e-002) + cl0 * (-9.1273e-002)\
        + mach * (2.1845e-001)\
        + (cl0 * mach) * (3.2202e-002) + (cl0**2) * (1.6325e+000)\
        + (mach**2) * (-1.3680e-001)\
        + (cl0 * mach)**2 * (5.7526e-002)\
        + (cl0**3) * (-1.1575e+000) + (mach**3) * (3.8791e-002)\
        + (cl0 * mach)**3 * (-2.4002e-001)\
        + (cl0**4) * (-8.5306e+000)\
        + (mach**4) * (-5.2527e-003)\
        + (cl0 * mach)**4 * (3.5543e-001)\
        + (cl0**5) * (1.7259e+001) + (mach**5) * (2.7435e-004)\
        + (cl0 * mach)**5 * (-1.4983e-001)
        
        cd_e = +(0) * 1 + mach * (0) + alpha * (0) + le * (0)\
        + (alpha * le) * (-3.6923e-005) + (alpha * mach) * (1.5100e-005)\
        + (mach * le) * (1.3641e-007)\
        + ((alpha * mach) * le) * (5.1142e-006)\
        + (mach**2) * (0) + (alpha**2) * (0) + (le**2) * (1.2125e-005)\
        + (alpha * mach * le)**2 * (3.5662e-009)\
        + (alpha * le)**2 * (-1.3848e-008)\
        + (alpha * mach)**2 * (-4.7972e-007)\
        + (mach * le)**2 * (-3.3763e-007)\
        + (mach**3) * (0) + (alpha**3) * (-4.6045e-008)\
        + (le**3) * (3.9119e-008)\
        + (alpha * mach * le)**3 * (-9.7714e-013)\
        + (mach**4) * (9.6475e-007)\
        + (alpha**4) * (1.5015e-008) + (le**4) * (4.5137e-009)\
        + (alpha * mach * le)**4 * (-6.6207e-016)\
        + (mach**5) * (-3.2682e-007)\
        + (alpha**5) * (-3.5360e-010) + (le**5) * (-1.1538e-010)\
        + (alpha * mach * le)**5 * (4.1917e-019)
        
        cd_a = +(0) * 1 + mach * (0) + alpha * (0) + re * (0)\
        + (alpha * re) * (-3.6923e-005) + (alpha * mach) * (1.5100e-005)\
        + (mach * re) * (1.3641e-007)\
        + ((alpha * mach) * re) * (5.1142e-006)\
        + (mach**2) * (0) + (alpha**2) * (0) + (re**2) * (1.2125e-005)\
        + (alpha * mach * re)**2 * (3.5662e-009)\
        + (alpha * re)**2 * (-1.3848e-008)\
        + (alpha * mach)**2 * (-4.7972e-007)\
        + (mach * re)**2 * (-3.3763e-007)\
        + (mach**3) * (0) + (alpha**3) * (-4.6045e-008)\
        + (re**3) * (3.9119e-008)\
        + (alpha * mach * re)**3 * (-9.7714e-013)\
        + (mach**4) * (9.6475e-007)\
        + (alpha**4) * (1.5015e-008) + (re**4) * (4.5137e-009)\
        + (alpha * mach * re)**4 * (-6.6207e-016)\
        + (mach**5) * (-3.2682e-007)\
        + (alpha**5) * (-3.5360e-010) + (re**5) * (-1.1538e-010)\
        + (alpha * mach * re)**5 * (4.1917e-019)
        
        cd_r = +(0) * 1 + mach * (0) + alpha * (0) + rud * (0)\
        + (alpha * rud) * (2.6425e-021)\
        + (alpha * mach) * (-9.8380e-006)\
        + (mach * rud) * (1.8193e-020)\
        + ((alpha * mach) * rud) * (1.0319e-021)\
        + (mach**2) * (0) + (alpha**2) * (0) + (rud**2) * (8.7608e-006)\
        + (alpha * mach * rud)**2 * (5.4045e-010)\
        + (alpha * rud)**2 * (-2.8939e-008)\
        + (alpha * mach)**2 * (2.1842e-007)\
        + (mach * rud)**2 * (-2.9646e-007)\
        + (mach**3) * (0) + (alpha**3) * (-9.0067e-007)\
        + (rud**3) * (-8.8556e-022)\
        + (alpha * mach * rud)**3 * (-5.2022e-027)\
        + (mach**4) * (1.3388e-006) + (alpha**4) * (1.6460e-007)\
        + (rud**4) * (4.6754e-010)\
        + (alpha * mach * rud)**4 * (2.6560e-016)\
        + (mach**5) * (-2.5185e-007)\
        + (alpha**5) * (-7.2766e-009) + (rud**5) * (1.5611e-024)\
        + (alpha * mach * rud)**5 * (5.4442e-033)
        
        cy0 = +(0) + mach * (0) + alpha * (-1.1185e-002)\
        + (alpha * mach) * (3.0432e-003) + (mach**2) * (-3.7586e-001)\
        + (alpha**2) * (3.4004e-003)\
        + (alpha * mach * mach)**2 * (-2.4047e-006)\
        + (alpha * alpha * mach)**2 * (3.6104e-007)\
        + (alpha * mach)**2 * (-8.7176e-005)\
        + (alpha * mach)**4 * (-5.3622e-010) + (mach**3) * (0)\
        + (alpha**3) * (-5.8160e-004) + (mach**4) * (9.4289e-002)\
        + (alpha**4) * (4.4848e-005) + (mach**5) * (-1.8384e-002)\
        + (alpha**5) * (-1.3021e-006)
        
        cy_e = -(-1.02E-06 - 1.12E-07 * alpha + 4.48E-07 * mach + 2.27E-07 * le\
        + 4.11E-09 * (alpha * mach) * le + 2.82E-09 * (alpha**2)\
        - 2.36E-08 * (mach**2) - 5.04E-08 * (le**2)\
        + 4.50E-14 * (alpha * mach * le)**2)
        
        cy_a = -1.02E-06 - 1.12E-07 * alpha + 4.48E-07 * mach + 2.27E-07 * re\
        + 4.11E-09 * (alpha * mach) * re + 2.82E-09 * (alpha**2)\
        - 2.36E-08 * (mach**2) - 5.04E-08 * (re**2)\
        + 4.50E-14 * (alpha * mach * re)**2
        
        cy_r = +(0) * 1 + mach * (0) + alpha * (0) + rud * (0)\
        + (alpha * rud) * (2.0067e-005)\
        + (alpha * mach) * (0) + (mach * rud) * (-5.7185e-004)\
        + ((alpha * mach) * rud) * (-1.5307e-005) + (mach**2) * (0)\
        + (alpha**2) * (0) + (rud**2) * (1.9243e-019)\
        + (alpha * mach * rud)**2 * (2.8011e-022)\
        + (alpha * rud)**2 * (-2.0404e-021)\
        + (alpha * mach)**2 * (-1.2673e-020)\
        + (mach * rud)**2 * (-1.7950e-020)\
        + (mach**3) * (0) + (alpha**3) * (-9.9873e-019)\
        + (rud**3) * (3.2768e-005)\
        + (alpha * mach * rud)**3 * (1.2674e-012)\
        + (mach**4) * (-3.8438e-020)\
        + (alpha**4) * (1.9239e-019) + (rud**4) * (7.7275e-023)\
        + (alpha * mach * rud)**4 * (-3.2592e-029)\
        + (mach**5) * (3.1048e-020)\
        + (alpha**5) * (-9.0794e-021) + (rud**5) * (-6.5825e-008)\
        + (alpha * mach * rud)**5 * (1.2684e-017)
        
        mlb = +(0) + mach * (0) + alpha * (5.9211e-004)\
        + (alpha * mach) * (-3.1579e-004) + (mach**2) * (-8.7296e-002)\
        + (alpha**2) * (-5.7398e-005)\
        + (alpha * mach * mach)**2 * (-1.1037e-006)\
        + (alpha * alpha * mach)**2 * (-6.8068e-008)\
        + (alpha * mach)**2 * (2.0549e-005)\
        + (alpha * mach)**4 * (3.6561e-009) + (mach**3) * (0)\
        + (alpha**3) * (-2.8226e-016) + (mach**4) * (2.0334e-002)\
        + (alpha**4) * (1.9013e-007) + (mach**5) * (-3.7733e-003)\
        + (alpha**5) * (-9.6648e-019)
        
        ml_e = -(3.570E-04 - 9.569E-05 * alpha - 3.598E-05 * mach + 1.170E-04 * le\
        + 2.794E-08 * (alpha * mach) * le + 4.950E-06 * (alpha**2)\
        + 1.411E-06 * (mach**2) - 1.160E-06 * (le**2)\
        - 4.641E-11 * (alpha * mach * le)**2)
        
        ml_a = 3.570E-04 - 9.569E-05 * alpha - 3.598E-05 * mach + 1.170E-04 * re\
        + 2.794E-08 * (alpha * mach) * re + 4.950E-06 * (alpha**2)\
        + 1.411E-06 * (mach**2) - 1.160E-06 * (re**2)\
        - 4.641E-11 * (alpha * mach * re)**2
        
        ml_r = -5.0103E-19 + 6.2723E-20 * alpha + 2.3418E-20 * mach\
        + 0.00011441 * rud - 2.6824E-06 * (alpha * rud)\
        - 3.4201E-21 * (alpha * mach) - 3.5496E-06 * (mach * rud)\
        + 5.5547E-08 * (alpha * mach) * rud
        
        mll_r = +3.82E-01 - 1.06E-01 * mach\
        + 1.94E-03 * alpha - 8.15E-05 * (alpha * mach)\
        + 1.45E-02 * (mach**2) - 9.76E-06 * (alpha**2)\
        + 4.49E-08 * (alpha * mach)**2\
        - 1.02E-03 * (mach**3) - 2.70E-07 * (alpha**3) + 3.56E-05 * (mach**4)\
        + 3.19E-08 * (alpha**4)\
        - 4.81E-07 * (mach**5) - 1.06E-09 * (alpha**5)
        
        mll_p = +(0) + mach * (0) + alpha * (-1.2668e-005)\
        + (alpha * mach) * (1.7282e-005) + (mach**2) * (-1.0966e-001)\
        + (alpha**2) * (1.0751e-005)\
        + (alpha * mach * mach)**2 * (-1.0989e-006)\
        + (alpha * alpha * mach)**2 * (6.1850e-009)\
        + (alpha * mach)**2 * (8.6481e-006)\
        + (alpha * mach)**4 * (-4.3707e-010)\
        + (mach**3) * (0)\
        + (alpha**3) * (-1.1567e-005) + (mach**4) * (2.6725e-002)\
        + (alpha**4) * (1.5082e-006) + (mach**5) * (-5.0800e-003)\
        + (alpha**5) * (-6.1276e-008)
        
        mnb = +(0) + mach * (0) + alpha * (-2.3745e-003)\
        + (alpha * mach) * (8.5307e-004)\
        + (mach**2) * (1.4474e-001)\
        + (alpha**2) * (5.3105e-004)\
        + (alpha * mach * mach)**2 * (-8.3462e-007)\
        + (alpha * alpha * mach)**2 * (1.3335e-007)\
        + (alpha * mach)**2 * (-2.7081e-005)\
        + (alpha * mach)**4 * (-1.3450e-009)\
        + (mach**3) * (0) + (alpha**3) * (-4.1046e-005)\
        + (mach**4) * (-3.9519e-002) + (alpha**4) * (-1.5141e-006)\
        + (mach**5) * (7.7646e-003) + (alpha**5) * (1.7278e-007)
        
        mn_a = +2.10E-04 + 1.83E-05 * alpha - 3.56E-05 * mach - 1.30E-05 * re\
        - 8.93E-08 * (alpha * mach) * re - 6.39E-07 * (alpha**2)\
        + 8.16E-07 * (mach**2) + 1.97E-06 * (re**2)\
        + 1.41E-11 * (alpha * mach * re)**2
        
        mn_e = -(2.10E-04 + 1.83E-05 * alpha - 3.56E-05 * mach - 1.30E-05 * le\
        - 8.93E-08 * (alpha * mach) * le - 6.39E-07 * (alpha**2)\
        + 8.16E-07 * (mach**2) + 1.97E-06 * (le**2)\
        + 1.41E-11 * (alpha * mach * le)**2)
        
        mn_r = +2.85E-18 - 3.59E-19 * alpha - 1.26E-19 * mach - 5.28E-04 * rud\
        + 1.39E-05 * (alpha * rud) + 1.57E-20 * (alpha * mach)\
        + 1.65E-05 * (mach * rud) - 3.13E-07 * (alpha * mach) * rud
        
        mnp = +(1.7000e-001) + alpha * (-6.4056e-018)\
        + mach * (1.1333e-002) + (alpha * mach) * (2.3467e-018)\
        + (alpha**2) * (2.0917e-019)\
        + (mach**2) * (-5.3333e-003)\
        + (alpha * mach)**2 * (-5.0665e-020)
        
        mnr = +(0) + mach * (0) + alpha * (-1.3332e-003)\
        + (alpha * mach) * (6.6899e-004)\
        + (mach**2) * (-1.0842e+000)\
        + (alpha**2) * (1.6434e-003)\
        + (alpha * mach * mach)**2 * (-4.4258e-006)\
        + (alpha * alpha * mach)**2 * (1.2017e-007)\
        + (alpha * mach)**2 * (1.0819e-005)\
        + (alpha * mach)**4 * (-2.8899e-009) + (mach**3) * (0)\
        + (alpha**3) * (-5.8118e-004) + (mach**4) * (2.7379e-001)\
        + (alpha**4) * (6.7994e-005) + (mach**5) * (-5.2435e-002)\
        + (alpha**5) * (-2.5848e-006)
        
        mm0 = +(-5.7643e-001) + mach * (1.0553e+000) + cl0 * (-3.7951e-001)\
        + (cl0 * mach) * (1.0483e-001) + (mach**2) * (-7.4344e-001)\
        + (cl0**2) * (-1.5412e-001)\
        + (cl0 * mach * mach)**2 * (-2.1133e-003)\
        + (cl0 * cl0 * mach)**2 * (-1.7858e-001)\
        + (cl0 * mach)**2 * (5.7805e-002)\
        + (cl0 * mach)**4 * (-3.8875e-003)\
        + (mach**3) * (2.5341e-001)\
        + (cl0**3) * (-4.9731e-001) + (mach**4) * (-4.1938e-002)\
        + (cl0**4) * (7.1784e+000) + (mach**5) * (2.7017e-003)\
        + (cl0**5) * (-1.0331e+001)
        
        mm_e = -5.67E-05 - 6.59E-05 * alpha - 1.51E-06 * mach + 2.89E-04 * le\
        + 4.48E-06 * (alpha * le) - 4.46E-06 * (alpha * mach)\
        - 5.87E-06 * (mach * le) + 9.72E-08 * (alpha * mach) * le
        
        mm_a = -5.67E-05 - 6.59E-05 * alpha - 1.51E-06 * mach + 2.89E-04 * re\
        + 4.48E-06 * (alpha * re) - 4.46E-06 * (alpha * mach)\
        - 5.87E-06 * (mach * re) + 9.72E-08 * (alpha * mach) * re
        
        mm_r = -2.79E-05 * alpha - 5.89E-08 * (alpha**2) + 1.58E-03 * (mach**2)\
        + 6.42E-08 * (alpha**3) - 6.69E-04 * (mach**3) - 2.10E-08 * (alpha**4)\
        + 1.05E-04 * (mach**4) + 1.43E-07 * (rud**4) + 3.14E-09 * (alpha**5)\
        - 7.74E-06 * (mach**5) - 4.77E-22 * (rud**5) - 2.18E-10 * (alpha**6)\
        + 2.70E-07 * (mach**6) - 3.38E-10 * (rud**6) + 5.74E-12 * (alpha**7)\
        - 3.58E-09 * (mach**7) + 2.63E-24 * (rud**7)
        
        mm_q = +(0) + mach * (0) + alpha * (-1.0828e-002)\
        + (alpha * mach) * (4.2311e-003)\
        + (mach**2) * (-6.1171e-001)\
        + (alpha**2) * (4.6974e-003)\
        + (alpha * mach * mach)**2 * (-1.1593e-005)\
        + (alpha * alpha * mach)**2 * (2.5378e-007)\
        + (alpha * mach)**2 * (-7.0964e-005)\
        + (alpha * mach)**4 * (4.1284e-008)\
        + (mach**3) * (0) + (alpha**3) * (-1.1414e-003)\
        + (mach**4) * (1.5903e-001)\
        + (alpha**4) * (1.1176e-004) + (mach**5) * (-3.0665e-002)\
        + (alpha**5) * (-3.8123e-006)

    else: # mach >= 4
        cl0 = -8.19E-02 + 4.70E-02 * mach + 1.86E-02 * alpha\
        - 4.73E-04 * (alpha * mach) - 9.19E-03 * (mach**2) - 1.52E-04 * (alpha**2)\
        + 5.99E-07 * (alpha * mach)**2 + 7.74E-04 * (mach**3)\
        + 4.08E-06 * (alpha**3) - 2.93E-05 * (mach**4) - 3.91E-07 * (alpha**4)\
        + 4.12E-07 * (mach**5) + 1.30E-08 * (alpha**5)
        
        cl_e = -1.45E-05 + 1.01E-04 * alpha + 7.10E-06 * mach - 4.14E-04 * le\
        - 3.51E-06 * (alpha * le) + 4.70E-06 * (alpha * mach)\
        + 8.72E-06 * (mach * le) - 1.70E-07 * (alpha * mach) * le
        
        cl_a = -1.45E-05 + 1.01E-04 * alpha + 7.10E-06 * mach - 4.14E-04 * re\
        - 3.51E-06 * (alpha * re) + 4.70E-06 * (alpha * mach)\
        + 8.72E-06 * (mach * re) - 1.70E-07 * (alpha * mach) * re
        
        cd0 = +8.717E-02 - 3.307E-02 * mach + 3.179E-03 * alpha\
        - 1.250E-04 * (alpha * mach) + 5.036E-03 * (mach**2)\
        - 1.100E-03 * (alpha**2) + 1.405E-07 * (alpha * mach)**2\
        - 3.658E-04 * (mach**3) + 3.175E-04 * (alpha**3) + 1.274E-05 * (mach**4)\
        - 2.985E-05 * (alpha**4) - 1.705E-07 * (mach**5) + 9.766E-07 * (alpha**5)
        
        cd_e = +1 * (4.5548e-004) + alpha * (2.5411e-005) + mach * (-1.1436e-004)\
        + le * (-3.6417e-005) + ((alpha * mach) * le) * (-5.3015e-007)\
        + (alpha**2) * (3.2187e-006) + (mach**2) * (3.0140e-006)\
        + (le**2) * (6.9629e-006)\
        + (alpha * mach * le)**2 * (2.1026e-012)
        
        cd_a = +1 * (4.5548e-004) + alpha * (2.5411e-005) + mach * (-1.1436e-004)\
        + re * (-3.6417e-005) + ((alpha * mach) * re) * (-5.3015e-007)\
        + (alpha**2) * (3.2187e-006) + (mach**2) * (3.0140e-006)\
        + (re**2) * (6.9629e-006)\
        + (alpha * mach * re)**2 * (2.1026e-012)
        
        cd_r = +7.50E-04 - 2.29E-05 * alpha - 9.69E-05 * mach - 1.83E-06 * rud\
        + 9.13E-09 * (alpha * mach) * rud + 8.76E-07 * (alpha**2)\
        + 2.70E-06 * (mach**2) + 1.97E-06 * (rud**2)\
        - 1.77E-11 * (alpha * mach * rud)**2
        
        cy0 = +(0) + mach * (-2.9253e-001) + alpha * (2.8803e-003)\
        + (alpha * mach) * (-2.8943e-004) + (mach**2) * (5.4822e-002)\
        + (alpha**2) * (7.3535e-004)\
        + (alpha * mach * mach)**2 * (-4.6490e-009)\
        + (alpha * alpha * mach)**2 * (-2.0675e-008)\
        + (alpha * mach)**2 * (4.6205e-006)\
        + (alpha * mach)**4 * (2.6144e-011)\
        + (mach**3) * (-4.3203e-003)\
        + (alpha**3) * (-3.7405e-004) + (mach**4) * (1.5495e-004)\
        + (alpha**4) * (2.8183e-005) + (mach**5) * (-2.0829e-006)\
        + (alpha**5) * (-5.2083e-007)
       
        cy_e = -(-1.02E-06 - 1.12E-07 * alpha + 4.48E-07 * mach + 2.27E-07 * le\
        + 4.11E-09 * (alpha * mach) * le + 2.82E-09 * (alpha**2) - 2.36E-08 * (mach**2)\
        - 5.04E-08 * (le**2) + 4.50E-14 * (alpha * mach * le)**2)
        
        cy_a = -1.02E-06 - 1.12E-07 * alpha + 4.48E-07 * mach + 2.27E-07 * re\
        + 4.11E-09 * (alpha * mach) * re + 2.82E-09 * (alpha**2) - 2.36E-08 * (mach**2)\
        - 5.04E-08 * (re**2) + 4.50E-14 * (alpha * mach * re)**2
        
        cy_r = -1.43E-18 + 4.86E-20 * alpha + 1.86E-19 * mach + 3.84E-04 * rud\
        - 1.17E-05 * (alpha * rud) - 1.07E-05 * (mach * rud)\
        + 2.60E-07 * (alpha * mach) * rud
        
        mlb = -1.402E-01 + 3.326E-02 * mach - 7.590E-04 * alpha\
        + 8.596E-06 * (alpha * mach) - 3.794E-03 * (mach**2)\
        + 2.354E-06 * (alpha**2) - 1.044E-08 * (alpha * mach)**2\
        + 2.219E-04 * (mach**3) - 8.964E-18 * (alpha**3) - 6.462E-06 * (mach**4)\
        + 3.803E-19 * (alpha**4) + 7.419E-08 * (mach**5) - 3.353E-21 * (alpha**5)
        
        ml_a = +3.570E-04 - 9.569E-05 * alpha - 3.598E-05 * mach + 1.170E-04 * re\
        + 2.794E-08 * (alpha * mach) * re + 4.950E-06 * (alpha**2)\
        + 1.411E-06 * (mach**2) - 1.160E-06 * (re**2)\
        - 4.641E-11 * (alpha * mach * re)**2
        
        ml_e = -(3.570E-04 - 9.569E-05 * alpha - 3.598E-05 * mach + 1.170E-04 * le\
        + 2.794E-08 * (alpha * mach) * le + 4.950E-06 * (alpha**2)\
        + 1.411E-06 * (mach**2) - 1.160E-06 * (le**2)\
        - 4.641E-11 * (alpha * mach * le)**2)
        
        ml_r = -5.0103E-19 + 6.2723E-20 * alpha + 2.3418E-20 * mach\
        + 0.00011441 * rud - 2.6824E-06 * (alpha * rud)\
        - 3.4201E-21 * (alpha * mach) - 3.5496E-06 * (mach * rud)\
        + 5.5547E-08 * (alpha * mach) * rud
        
        mll_r = +3.82E-01 - 1.06E-01 * mach + 1.94E-03 * alpha\
        - 8.15E-05 * (alpha * mach) + 1.45E-02 * (mach**2) - 9.76E-06 * (alpha**2)\
        + 4.49E-08 * (alpha * mach)**2 - 1.02E-03 * (mach**3)\
        - 2.70E-07 * (alpha**3) + 3.56E-05 * (mach**4) + 3.19E-08 * (alpha**4)\
        - 4.81E-07 * (mach**5) - 1.06E-09 * (alpha**5)
        
        mll_p = -2.99E-01 + 7.47E-02 * mach + 1.38E-03 * alpha\
        - 8.78E-05 * (alpha * mach) - 9.13E-03 * (mach**2) - 2.04E-04 * (alpha**2)\
        - 1.52E-07 * (alpha * mach)**2 + 5.73E-04 * (mach**3)\
        - 3.86E-05 * (alpha**3) - 1.79E-05 * (mach**4) + 4.21E-06 * (alpha**4)\
        + 2.20E-07 * (mach**5) - 1.15E-07 * (alpha**5)
        
        mnb = +(0) + alpha * (6.9980e-004) + mach * (5.9115e-002)\
        + (alpha * mach) * (-7.5250e-005) + (alpha**2) * (2.5160e-004)\
        + (mach**2) * (-1.4824e-002)\
        + (alpha * mach)**2 * (-2.1924e-007)\
        + (alpha**3) * (-1.0777e-004) + (mach**3) * (1.2692e-003)\
        + (alpha * mach)**3 * (1.0707e-008)\
        + (alpha**4) * (9.4989e-006) + (mach**4) * (-4.7098e-005)\
        + (alpha * mach)**4 * (-5.5472e-011)\
        + (alpha**5) * (-2.5953e-007) + (mach**5) * (6.4284e-007)\
        + (alpha * mach)**5 * (8.5863e-014)
        
        mn_e = -(2.10E-04 + 1.83E-05 * alpha - 3.56E-05 * mach - 1.30E-05 * le\
        - 8.93E-08 * (alpha * mach) * le - 6.39E-07 * (alpha**2) + 8.16E-07 * (mach**2)\
        + 1.97E-06 * (le**2) + 1.41E-11 * (alpha * mach * le)**2)
        
        mn_a = 2.10E-04 + 1.83E-05 * alpha - 3.56E-05 * mach - 1.30E-05 * re\
        - 8.93E-08 * (alpha * mach) * re - 6.39E-07 * (alpha**2) + 8.16E-07 * (mach**2)\
        + 1.97E-06 * (re**2) + 1.41E-11 * (alpha * mach * re)**2
        
        mn_r = +2.85E-18 - 3.59E-19 * alpha - 1.26E-19 * mach - 5.28E-04 * rud\
        + 1.39E-05 * (alpha * rud) + 1.57E-20 * (alpha * mach)\
        + 1.65E-05 * (mach * rud)\
        - 3.13E-07 * (alpha * mach) * rud
        
        mnp = +3.68E-01 - 9.79E-02 * mach + 7.61E-16 * alpha + 1.24E-02 * (mach**2)\
        - 4.64E-16 * (alpha**2) - 8.05E-04 * (mach**3) + 1.01E-16 * (alpha**3)\
        + 2.57E-05 * (mach**4)\
        - 9.18E-18 * (alpha**4) - 3.20E-07 * (mach**5) + 2.96E-19 * (alpha**5)
        
        mnr = -2.41E+00 + 5.96E-01 * mach - 2.74E-03 * alpha\
        + 2.09E-04 * (alpha * mach) - 7.57E-02 * (mach**2)\
        + 1.15E-03 * (alpha**2) - 6.53E-08 * (alpha * mach)**2\
        + 4.90E-03 * (mach**3) - 3.87E-04 * (alpha**3) - 1.57E-04 * (mach**4)\
        + 3.60E-05 * (alpha**4) + 1.96E-06 * (mach**5) - 1.18E-06 * (alpha**5)
        
        mm0 = -2.192E-02 + 7.739E-03 * mach - 2.260E-03 * alpha\
        + 1.808E-04 * (alpha * mach) - 8.849E-04 * (mach**2)\
        + 2.616E-04 * (alpha**2) - 2.880E-07 * (alpha * mach)**2\
        + 4.617E-05 * (mach**3) - 7.887E-05 * (alpha**3) - 1.143E-06 * (mach**4)\
        + 8.288E-06 * (alpha**4) + 1.082E-08 * (mach**5) - 2.789E-07 * (alpha**5)
        
        mm_a = -5.67E-05 - 6.59E-05 * alpha - 1.51E-06 * mach + 2.89E-04 * re\
        + 4.48E-06 * (alpha * re) - 4.46E-06 * (alpha * mach)\
        - 5.87E-06 * (mach * re)\
        + 9.72E-08 * (alpha * mach) * re
        
        mm_e = -5.67E-05 - 6.59E-05 * alpha - 1.51E-06 * mach + 2.89E-04 * le\
        + 4.48E-06 * (alpha * le) - 4.46E-06 * (alpha * mach)\
        - 5.87E-06 * (mach * le)\
        + 9.72E-08 * (alpha * mach) * le
        
        mm_r = -2.79E-05 * alpha - 5.89E-08 * (alpha**2) + 1.58E-03 * (mach**2)\
        + 6.42E-08 * (alpha**3) - 6.69E-04 * (mach**3) - 2.10E-08 * (alpha**4)\
        + 1.05E-04 * (mach**4) + 1.43E-07 * (rud**4) + 3.14E-09 * (alpha**5)\
        - 7.74E-06 * (mach**5) - 4.77E-22 * (rud**5) - 2.18E-10 * (alpha**6)\
        + 2.70E-07 * (mach**6) - 3.38E-10 * (rud**6) + 5.74E-12 * (alpha**7)\
        - 3.58E-09 * (mach**7) + 2.63E-24 * (rud**7)
        
        mm_q = -1.36E+00 + 3.86E-01 * mach + 7.85E-04 * alpha\
        + 1.40E-04 * (alpha * mach) - 5.42E-02 * (mach**2)\
        + 2.36E-03 * (alpha**2) - 1.95E-06 * (alpha * mach)**2\
        + 3.80E-03 * (mach**3) - 1.48E-03 * (alpha**3) - 1.30E-04 * (mach**4)\
        + 1.69E-04 * (alpha**4) + 1.71E-06 * (mach**5) - 5.93E-06 * (alpha**5)

    
    # --- Final calculations ---
    # Beta and Omegas should be in radians for these final equations
    cd = cd0 + cd_e + cd_a + cd_r
    cl = cl0 + cl_e + cl_a
    cy = cy0 * beta_rad + cy_e + cy_a + cy_r
    ml = mlb * beta_rad + ml_e + ml_a + ml_r + (mll_p * omega_x_rad + mll_r * omega_z_rad) * b / (2 * vel)
    mn = mnb * beta_rad + mn_e + mn_a + mn_r + (mnp * omega_x_rad + mnr * omega_z_rad) * b / (2 * vel)
    mm = mm0 + mm_e + mm_a + mm_r + mm_q * omega_y_rad * c / (2 * vel)

    return np.array([cd, cl, cy, ml, mm, mn])
