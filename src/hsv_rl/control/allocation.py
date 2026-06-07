import numpy as np

from hsv_rl.physics.aerodynamics import coefficients_six_dof_fand_m

class ControlAllocator:
    """
    一个集成了控制分配和实际力矩计算的类。
    
    该类实现了两种核心功能：
    1. calculate_deflections: 根据期望的控制力矩，计算所需的舵偏角指令，并施加物理限制。
    2. calculate_actual_moment: 根据一组给定的舵偏角，计算出飞行器实际产生的控制力矩。
    
    这种封装便于在仿真和控制循环中进行调用。
    """
    def __init__(self, c_ref, b_ref, s_ref, delta_limit_deg=30.0):
        """
        初始化控制分配器。

        Args:
            c_ref (float): 平均气动弦长 (m)
            b_ref (float): 翼展 (m)
            s_ref (float): 参考面积 (m^2)
            delta_limit_deg (float): 舵面最大偏转角限制 (度), 默认为±30度。
        """
        if not all(val > 0 for val in [c_ref, b_ref, s_ref]):
            raise ValueError("Reference dimensions (c, b, s) must be positive.")
        self.c_ref = c_ref
        self.b_ref = b_ref
        self.s_ref = s_ref
        self.delta_limit_rad = np.deg2rad(delta_limit_deg)

    def calculate_deflections(self, mach, alpha_rad, beta_rad, current_deltas_rad, 
                              vel, p_rad, q_rad, r_rad, m_c_exp_Nm, rho):
        """
        根据期望力矩，通过局部线性化计算所需的舵偏指令，并进行限幅。

        Args:
            mach (float): 马赫数
            alpha_rad (float): 攻角 (弧度)
            beta_rad (float): 侧滑角 (弧度)
            current_deltas_rad (np.ndarray): 当前的舵偏角 [delta_e, delta_a, delta_r] (弧度)
            vel (float): 速度 (m/s)
            p_rad (float): 滚转角速度 (rad/s)
            q_rad (float): 俯仰角速度 (rad/s)
            r_rad (float): 偏航角速度 (rad/s)
            m_c_exp_Nm (np.ndarray): 期望的控制力矩 [Mx, My, Mz] (N·m)
            rho (float): 大气密度 (kg/m^3)

        Returns:
            np.ndarray: 经过限幅后的舵偏指令 [delta_e, delta_a, delta_r] (弧度)
        """
        # 数值微分使用的微小扰动量 (弧度)
        linear_rad = np.deg2rad(0.01)

        # 1. 计算当前舵偏下的基础力矩系数
        aero_base = coefficients_six_dof_fand_m(mach, alpha_rad, beta_rad, 
                                                current_deltas_rad[0], current_deltas_rad[1], current_deltas_rad[2], 
                                                self.c_ref, self.b_ref, vel, p_rad, q_rad, r_rad)
        m_c_0_coeffs = aero_base[3:6] # 提取 [ml, mm, mn]

        # 2. 通过中心差分法计算舵效矩阵 k_Delta (雅可比矩阵)
        k_Delta = np.zeros((3, 3))
        for i in range(3):
            deltas_plus = current_deltas_rad.copy()
            deltas_plus[i] += linear_rad
            aero_plus = coefficients_six_dof_fand_m(mach, alpha_rad, beta_rad, 
                                                    deltas_plus[0], deltas_plus[1], deltas_plus[2], 
                                                    self.c_ref, self.b_ref, vel, p_rad, q_rad, r_rad)
            
            deltas_minus = current_deltas_rad.copy()
            deltas_minus[i] -= linear_rad
            aero_minus = coefficients_six_dof_fand_m(mach, alpha_rad, beta_rad, 
                                                     deltas_minus[0], deltas_minus[1], deltas_minus[2], 
                                                     self.c_ref, self.b_ref, vel, p_rad, q_rad, r_rad)
            
            k_Delta[:, i] = (aero_plus[3:6] - aero_minus[3:6]) / (2 * linear_rad)

        # 3. 计算线性化模型的常数项 b_Delta (力矩系数)
        b_Delta_coeffs = m_c_0_coeffs - k_Delta @ current_deltas_rad

        # 4. 将期望力矩 (N·m) 转换为期望力矩系数
        q_bar = 0.5 * rho * vel**2
        moment_to_coeff_vector = 1 / (q_bar * self.s_ref * np.array([self.b_ref, self.c_ref, self.b_ref]))
        m_c_exp_coeffs = m_c_exp_Nm * moment_to_coeff_vector

        # 5. 求解线性方程组，得到理论舵偏
        target_moment_diff = m_c_exp_coeffs - b_Delta_coeffs
        theoretical_deltas_rad = np.linalg.pinv(k_Delta) @ target_moment_diff

        # 6. 对舵偏指令进行限幅，以符合物理实际
        saturated_deltas_rad = np.clip(theoretical_deltas_rad, -self.delta_limit_rad, self.delta_limit_rad)

        return saturated_deltas_rad

    def calculate_actual_moment(self, mach, alpha_rad, beta_rad, deltas_rad, 
                                vel, p_rad, q_rad, r_rad, rho):
        """
        根据给定的舵偏角，计算实际产生的控制力矩。

        Args:
            mach (float): 马赫数
            alpha_rad (float): 攻角 (弧度)
            beta_rad (float): 侧滑角 (弧度)
            deltas_rad (np.ndarray): 需要计算力矩的舵偏角 [delta_e, delta_a, delta_r] (弧度)
            vel (float): 速度 (m/s)
            p_rad (float): 滚转角速度 (rad/s)
            q_rad (float): 俯仰角速度 (rad/s)
            r_rad (float): 偏航角速度 (rad/s)
            rho (float): 大气密度 (kg/m^3)

        Returns:
            np.ndarray: 实际产生的控制力矩 [Mx, My, Mz] (N·m)
        """
        # 1. 直接调用气动模型计算给定舵偏下的力矩系数
        aero_coeffs = coefficients_six_dof_fand_m(mach, alpha_rad, beta_rad, 
                                                  deltas_rad[0], deltas_rad[1], deltas_rad[2], 
                                                  self.c_ref, self.b_ref, vel, p_rad, q_rad, r_rad)
        moment_coeffs = aero_coeffs[3:6] # 提取 [ml, mm, mn]

        # 2. 将力矩系数转换为实际力矩 (N·m)
        q_bar = 0.5 * rho * vel**2
        coeff_to_moment_vector = q_bar * self.s_ref * np.array([self.b_ref, self.c_ref, self.b_ref])
        actual_moment_Nm = moment_coeffs * coeff_to_moment_vector

        return actual_moment_Nm

if __name__ == '__main__':
    # --- 使用示例 ---
    # 定义飞行器基本参数
    C_ref = 24.384
    B_ref = 18.288
    S_ref = 334.73
    
    # 实例化控制分配器，使用默认的±30度限制
    allocator = ControlAllocator(c_ref=C_ref, b_ref=B_ref, s_ref=S_ref, delta_limit_deg=30.0)

    # 定义飞行状态
    Ma = 10.0
    alpha = np.deg2rad(5.0)
    beta = np.deg2rad(0.0)
    V = 5000
    p = 0.0
    q = 0.0
    r = 0.0
    rho_env = 0.02 # 假设大气密度

    # 当前舵偏 (rad), 作为线性化的操作点
    current_deltas = np.deg2rad(np.array([-10.0, -10.0, 0.0]))

    # 期望的控制力矩 (N·m)
    m_c_exp_Nm = np.array([1e7, 2e7, 5e6])

    # --- 步骤 1: 根据期望力矩计算舵偏 ---
    final_deltas_cmd_rad = allocator.calculate_deflections(
        Ma, alpha, beta, current_deltas, V, p, q, r, m_c_exp_Nm, rho_env
    )
    
    print("--- 控制分配计算 ---")
    print(f"期望力矩 (N·m): {m_c_exp_Nm}")
    print(f"限幅后的舵偏指令 (rad): {final_deltas_cmd_rad}")
    print(f"限幅后的舵偏指令 (deg): {np.rad2deg(final_deltas_cmd_rad)}")
    print("-" * 20)

    # --- 步骤 2: 根据限幅后的舵偏，反算实际产生的力矩以作验证 ---
    actual_moment = allocator.calculate_actual_moment(
        Ma, alpha, beta, final_deltas_cmd_rad, V, p, q, r, rho_env
    )
    
    print("--- 实际力矩验证 ---")
    print(f"使用限幅后舵偏产生的实际力矩 (N·m): {actual_moment}")
    
    moment_error = actual_moment - m_c_exp_Nm
    print(f"力矩误差 (N·m): {moment_error}")
    print(f"力矩误差百分比: {np.abs(moment_error / m_c_exp_Nm) * 100} %")

