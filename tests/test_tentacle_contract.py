import numpy as np
import pytest

from confined_dual_continuum.domain import ArmCommand, RobotCommand
from confined_dual_continuum.domain.tentacle_contract import (
    EXECUTOR_TENDON_COUNT,
    OBSERVER_TENDON_COUNT,
    TOTAL_TENDON_COUNT,
    ArmTendonFrame,
    AxisCalibration,
    TentacleFrame,
    flatten_arm_commands,
    plc_position_to_relative_m,
    relative_position_to_plc_mm,
    relative_rate_to_plc_mmps,
    split_tendon_frame,
)


def make_arm(offset: float) -> ArmCommand:
    return ArmCommand(
        bending_rate=np.arange(6, dtype=float) + offset,
        tendon_rate_mps=np.arange(9, dtype=float) + offset,
        tendon_target_m=np.arange(9, dtype=float) * 0.001 + offset,
    )


def test_flatten_keeps_executor_then_observer_and_excludes_base_twist():
    executor = make_arm(1.0)
    observer = make_arm(2.0)
    command = RobotCommand(np.arange(6, dtype=float) + 100.0, executor, observer)

    frame = flatten_arm_commands(command)

    assert frame.target_m.shape == (TOTAL_TENDON_COUNT,)
    assert frame.rate_mps.shape == (TOTAL_TENDON_COUNT,)
    np.testing.assert_array_equal(frame.target_m[:EXECUTOR_TENDON_COUNT], executor.tendon_target_m)
    np.testing.assert_array_equal(frame.target_m[EXECUTOR_TENDON_COUNT:], observer.tendon_target_m)
    assert not np.any(np.isclose(frame.target_m, command.base_twist_world[0]))


def test_split_restores_two_nine_tendon_frames_without_loss():
    frame = flatten_arm_commands(make_arm(1.0), make_arm(2.0))

    executor, observer = split_tendon_frame(frame)

    assert executor.arm == "executor"
    assert observer.arm == "observer"
    np.testing.assert_array_equal(executor.target_m, frame.target_m[:9])
    np.testing.assert_array_equal(observer.rate_mps, frame.rate_mps[9:])


@pytest.mark.parametrize(
    "builder",
    [
        lambda: TentacleFrame(np.zeros(17), np.zeros(18)),
        lambda: TentacleFrame(np.zeros(18), np.full(18, np.nan)),
        lambda: TentacleFrame(np.zeros(18), np.zeros(18), position_unit="mm"),
    ],
)
def test_invalid_frame_is_rejected(builder):
    with pytest.raises(ValueError):
        split_tendon_frame(builder())


def test_axis_boundary_converts_position_and_rate_with_sign_and_scale():
    calibration = [
        AxisCalibration(
            sign=-1,
            neutral_mm=25.0,
            minimum_mm=-75.0,
            maximum_mm=125.0,
            maximum_velocity_mmps=100.0,
            maximum_acceleration_mmps2=200.0,
        )
    ] * TOTAL_TENDON_COUNT
    relative = np.full(TOTAL_TENDON_COUNT, 0.010)
    rate = np.full(TOTAL_TENDON_COUNT, 0.002)

    target_mm = relative_position_to_plc_mm(relative, calibration)
    velocity_mmps = relative_rate_to_plc_mmps(rate, calibration)

    np.testing.assert_allclose(target_mm, 15.0)
    np.testing.assert_allclose(velocity_mmps, -2.0)
    np.testing.assert_allclose(
        plc_position_to_relative_m(target_mm, calibration), relative
    )


def test_wrong_arm_and_invalid_calibration_are_rejected():
    with pytest.raises(ValueError):
        ArmTendonFrame("base", np.zeros(9), np.zeros(9))
    with pytest.raises(TypeError):
        flatten_arm_commands(make_arm(1.0))
    with pytest.raises(ValueError):
        AxisCalibration(
            sign=0,
            neutral_mm=0.0,
            minimum_mm=-1.0,
            maximum_mm=1.0,
            maximum_velocity_mmps=1.0,
            maximum_acceleration_mmps2=1.0,
        )
