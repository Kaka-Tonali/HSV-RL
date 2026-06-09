from __future__ import annotations


class TerminationMonitor:
    def __init__(self, surface_saturation_fail_steps: int = 120, moment_error_fail_steps: int = 40) -> None:
        self.surface_saturation_fail_steps = surface_saturation_fail_steps
        self.moment_error_fail_steps = moment_error_fail_steps

    def baseline_stop_reason(self, base_done_reason: str | None, saturation_count: int, moment_error_count: int) -> str | None:
        if base_done_reason is not None:
            return base_done_reason
        if saturation_count >= self.surface_saturation_fail_steps:
            return "surface_saturation"
        if moment_error_count >= self.moment_error_fail_steps:
            return "moment_error"
        return None
