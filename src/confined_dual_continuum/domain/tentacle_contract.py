"""Dual-arm tendon frames, unit conversion, and per-axis bounds."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from confined_dual_continuum.domain.state import ArmCommand, RobotCommand

EXECUTOR_TENDON_COUNT = 9
OBSERVER_TENDON_COUNT = 9
TOTAL_TENDON_COUNT = EXECUTOR_TENDON_COUNT + OBSERVER_TENDON_COUNT
POSITION_UNIT_M = "m"
RATE_UNIT_MPS = "m/s"
PLC_POSITION_UNIT_MM = "mm"
PLC_RATE_UNIT_MMPS = "mm/s"


def _finite_vector(values: np.ndarray, size: int, name: str) -> np.ndarray:
    result = np.asarray(values, dtype=float)
    if result.shape != (size,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} 必须是长度为 {size} 的有限向量。")
    return result.copy()


@dataclass(frozen=True)
class ArmTendonFrame:
    """单臂九肌腱帧，位置单位 m、速率单位 m/s。"""

    arm: str
    target_m: np.ndarray
    rate_mps: np.ndarray

    def __post_init__(self) -> None:
        if self.arm not in {"executor", "observer"}:
            raise ValueError("arm 必须是 executor 或 observer。")
        object.__setattr__(
            self,
            "target_m",
            _finite_vector(self.target_m, EXECUTOR_TENDON_COUNT, "target_m"),
        )
        object.__setattr__(
            self,
            "rate_mps",
            _finite_vector(self.rate_mps, EXECUTOR_TENDON_COUNT, "rate_mps"),
        )


@dataclass(frozen=True)
class TentacleFrame:
    """展平后的 18 通道帧，顺序固定为 Executor 后 Observer。"""

    target_m: np.ndarray
    rate_mps: np.ndarray
    position_unit: str = POSITION_UNIT_M
    rate_unit: str = RATE_UNIT_MPS

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "target_m",
            _finite_vector(self.target_m, TOTAL_TENDON_COUNT, "target_m"),
        )
        object.__setattr__(
            self,
            "rate_mps",
            _finite_vector(self.rate_mps, TOTAL_TENDON_COUNT, "rate_mps"),
        )


def flatten_arm_commands(
    executor_or_command: ArmCommand | RobotCommand,
    observer: ArmCommand | None = None,
) -> TentacleFrame:
    """按合同展平两个独立的 ArmCommand。

    接收 RobotCommand 时只消费两个臂的肌腱字段，明确丢弃 base_twist_world；
    这样基座自由度不会越过 18 通道边界。
    """

    if isinstance(executor_or_command, RobotCommand):
        if observer is not None:
            raise ValueError("RobotCommand 不能同时传入 observer。")
        executor = executor_or_command.executor
        observer_command = executor_or_command.observer
    elif isinstance(executor_or_command, ArmCommand) and isinstance(observer, ArmCommand):
        executor = executor_or_command
        observer_command = observer
    else:
        raise TypeError("必须传入 RobotCommand，或 executor/observer 两个 ArmCommand。")

    executor_frame = ArmTendonFrame(
        "executor", executor.tendon_target_m, executor.tendon_rate_mps
    )
    observer_frame = ArmTendonFrame(
        "observer", observer_command.tendon_target_m, observer_command.tendon_rate_mps
    )
    return TentacleFrame(
        np.concatenate((executor_frame.target_m, observer_frame.target_m)),
        np.concatenate((executor_frame.rate_mps, observer_frame.rate_mps)),
    )


def split_tendon_frame(frame: TentacleFrame) -> tuple[ArmTendonFrame, ArmTendonFrame]:
    """无损拆分 18 通道帧，返回 Executor、Observer 两个九维帧。"""

    if not isinstance(frame, TentacleFrame):
        raise TypeError("frame 必须是 TentacleFrame。")
    if frame.position_unit != POSITION_UNIT_M or frame.rate_unit != RATE_UNIT_MPS:
        raise ValueError("18 通道核心帧必须使用 m 和 m/s 单位。")
    return (
        ArmTendonFrame("executor", frame.target_m[:9], frame.rate_mps[:9]),
        ArmTendonFrame("observer", frame.target_m[9:], frame.rate_mps[9:]),
    )


@dataclass(frozen=True)
class AxisCalibration:
    """单轴边界标定；未知硬件字段不得填入有效值。"""

    sign: int
    neutral_mm: float
    minimum_mm: float
    maximum_mm: float
    maximum_velocity_mmps: float
    maximum_acceleration_mmps2: float
    scale_mm_per_m: float = 1000.0
    enabled: bool = False
    physical_axis_name: str = ""
    calibration_version: str = ""

    def __post_init__(self) -> None:
        if self.sign not in (-1, 1):
            raise ValueError("sign 只能为 +1 或 -1。")
        values = (
            self.neutral_mm,
            self.minimum_mm,
            self.maximum_mm,
            self.maximum_velocity_mmps,
            self.maximum_acceleration_mmps2,
            self.scale_mm_per_m,
        )
        if not all(np.isfinite(value) for value in values):
            raise ValueError("轴标定值必须为有限数。")
        if self.minimum_mm >= self.maximum_mm:
            raise ValueError("轴最小值必须小于最大值。")
        if self.maximum_velocity_mmps <= 0.0 or self.maximum_acceleration_mmps2 <= 0.0:
            raise ValueError("轴速度和加速度上限必须为正。")
        if self.scale_mm_per_m <= 0.0:
            raise ValueError("scale_mm_per_m 必须为正。")
        if self.enabled and (not self.physical_axis_name or not self.calibration_version):
            raise ValueError("启用轴必须有物理轴名和标定版本证据。")


def _calibrations(values: Sequence[AxisCalibration]) -> tuple[AxisCalibration, ...]:
    result = tuple(values)
    if len(result) != TOTAL_TENDON_COUNT:
        raise ValueError("轴标定表必须恰好包含 18 行。")
    if not all(isinstance(item, AxisCalibration) for item in result):
        raise TypeError("轴标定表只能包含 AxisCalibration。")
    return result


def relative_position_to_plc_mm(
    relative_m: np.ndarray, calibrations: Sequence[AxisCalibration]
) -> np.ndarray:
    """将相对中性位置转换为绝对 PLC 位置，并检查软件限位。"""

    relative = _finite_vector(relative_m, TOTAL_TENDON_COUNT, "relative_m")
    axes = _calibrations(calibrations)
    result = np.asarray(
        [axis.neutral_mm + axis.sign * axis.scale_mm_per_m * value for axis, value in zip(axes, relative, strict=True)],
        dtype=float,
    )
    lower = np.asarray([axis.minimum_mm for axis in axes])
    upper = np.asarray([axis.maximum_mm for axis in axes])
    if np.any(result < lower) or np.any(result > upper):
        raise ValueError("绝对位置超出轴映射表限位。")
    return result


def plc_position_to_relative_m(
    actual_mm: np.ndarray, calibrations: Sequence[AxisCalibration]
) -> np.ndarray:
    """将 PLC 反馈位置转换为相对中性米制位移。"""

    actual = _finite_vector(actual_mm, TOTAL_TENDON_COUNT, "actual_mm")
    axes = _calibrations(calibrations)
    return np.asarray(
        [axis.sign * (value - axis.neutral_mm) / axis.scale_mm_per_m for axis, value in zip(axes, actual, strict=True)],
        dtype=float,
    )


def relative_rate_to_plc_mmps(
    relative_rate_mps: np.ndarray, calibrations: Sequence[AxisCalibration]
) -> np.ndarray:
    """将相对肌腱速率转换为带方向的 PLC 速率。"""

    rate = _finite_vector(relative_rate_mps, TOTAL_TENDON_COUNT, "relative_rate_mps")
    axes = _calibrations(calibrations)
    result = np.asarray(
        [axis.sign * axis.scale_mm_per_m * value for axis, value in zip(axes, rate, strict=True)],
        dtype=float,
    )
    maximum = np.asarray([axis.maximum_velocity_mmps for axis in axes])
    if np.any(np.abs(result) > maximum):
        raise ValueError("目标速率超出轴映射表限速。")
    return result
