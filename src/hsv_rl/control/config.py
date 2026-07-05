from __future__ import annotations

from hsv_rl.core.params import ControllerParameters

CONTROLLER_PARAMETER_ORDER = (
    "A_a",
    "B_a",
    "M_a",
    "A_aL",
    "B_aL",
    "M_aL",
    "A_a_eta",
    "B_a_eta",
    "M_a_eta",
)

DEFAULT_PARAM_SCALES = {
    "gain_scale": 1.0,
    "integral_scale": 1.0,
    "A_a_eta": 0.08,
    "B_a_eta": 0.08,
    "M_a_eta": 0.08,
}

BASE_CONTROLLER_PARAMS = {
    "A_a_base": 5.0,
    "B_a_base": 5.0,
    "M_a_base": 5.0,
    "A_aL_base": 2.5,
    "B_aL_base": 2.5,
    "M_aL_base": 2.5,
}


def default_parameter_state() -> dict[str, float]:
    return dict(DEFAULT_PARAM_SCALES)


def default_controller_parameter_state() -> dict[str, float]:
    return {
        "A_a": BASE_CONTROLLER_PARAMS["A_a_base"],
        "B_a": BASE_CONTROLLER_PARAMS["B_a_base"],
        "M_a": BASE_CONTROLLER_PARAMS["M_a_base"],
        "A_aL": BASE_CONTROLLER_PARAMS["A_aL_base"],
        "B_aL": BASE_CONTROLLER_PARAMS["B_aL_base"],
        "M_aL": BASE_CONTROLLER_PARAMS["M_aL_base"],
        "A_a_eta": DEFAULT_PARAM_SCALES["A_a_eta"],
        "B_a_eta": DEFAULT_PARAM_SCALES["B_a_eta"],
        "M_a_eta": DEFAULT_PARAM_SCALES["M_a_eta"],
    }


def controller_parameters_from_state(parameter_state: dict[str, float]) -> ControllerParameters:
    if all(key in parameter_state for key in CONTROLLER_PARAMETER_ORDER):
        return ControllerParameters.from_mapping(parameter_state)

    gain_scale = float(parameter_state["gain_scale"])
    integral_scale = float(parameter_state["integral_scale"])
    return ControllerParameters(
        A_a=BASE_CONTROLLER_PARAMS["A_a_base"] * gain_scale,
        B_a=BASE_CONTROLLER_PARAMS["B_a_base"] * gain_scale,
        M_a=BASE_CONTROLLER_PARAMS["M_a_base"] * gain_scale,
        A_aL=BASE_CONTROLLER_PARAMS["A_aL_base"] * integral_scale,
        B_aL=BASE_CONTROLLER_PARAMS["B_aL_base"] * integral_scale,
        M_aL=BASE_CONTROLLER_PARAMS["M_aL_base"] * integral_scale,
        A_a_eta=float(parameter_state["A_a_eta"]),
        B_a_eta=float(parameter_state["B_a_eta"]),
        M_a_eta=float(parameter_state["M_a_eta"]),
    )
