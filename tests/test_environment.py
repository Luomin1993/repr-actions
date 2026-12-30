from dataclasses import replace
import json
import numpy as np
import pytest
from pathlib import Path
from agrp import Action, EnvironmentConfig, Heading, Scenario, TrafficEnv, load_config
from agrp.config import FlowConfig, LightConfig, RewardConfig
from agrp.envs.road_network import RoadNetwork
from agrp.envs.traffic_lights import TrafficLights
from agrp.envs.traffic_flow import TrafficFlow
from agrp.recording import TrajectoryRecorder, load_trajectory, verify_trajectory


def easy_config(**kwargs):
    return EnvironmentConfig(traffic_lights=LightConfig(enabled=False),
                             traffic_flow=FlowConfig(0, 1, 0), **kwargs)


def fixed(env, start=(2, 2), target=(6, 5), heading=0):
    return env.reset(options={"scenario": Scenario(start, target, heading, 123, 456)})


def test_grid_topology():
    network = RoadNetwork(7, 6)
    assert len(network.edges) == 71
    assert network.valid.sum() == 142
    assert network.valid[0, 0].tolist() == [False, True, True, False]
    with pytest.raises(ValueError):
        RoadNetwork(7, 6, [])


@pytest.mark.parametrize("heading,action,expected,expected_heading", [
    (0, 1, (1, 2), 3), (0, 2, (3, 2), 1), (0, 3, (2, 1), 0),
    (1, 1, (2, 1), 0), (1, 2, (2, 3), 2), (1, 3, (3, 2), 1),
    (2, 1, (3, 2), 1), (2, 2, (1, 2), 3), (2, 3, (2, 3), 2),
    (3, 1, (2, 3), 2), (3, 2, (2, 1), 0), (3, 3, (1, 2), 3),
])
def test_relative_turns(heading, action, expected, expected_heading):
    env = TrafficEnv(easy_config())
    fixed(env, heading=heading)
    _, _, _, _, info = env.step(action)
    assert env.vehicle.position == expected
    assert env.vehicle.heading == expected_heading
    assert info["event"] == "move"
    assert env.elapsed_steps == 1


def test_stop_boundary_and_invalid_input_are_distinct():
    env = TrafficEnv(easy_config())
    fixed(env, start=(0, 0), heading=0)
    assert env.action_mask().tolist() == [True, False, True, False]
    env.step(Action.STOP)
    assert env.vehicle.position == (0, 0) and env.vehicle.heading == 0
    _, _, _, _, info = env.step(Action.LEFT)
    assert info["event"] == "invalid" and info["invalid_actions"] == 1
    assert env.vehicle.heading == 0 and env.elapsed_steps == 2
    for invalid in (True, -1, 4, 1.2, "LEFT"):
        with pytest.raises(ValueError):
            env.step(invalid)
    assert env.elapsed_steps == 2


def test_red_signal_uses_incoming_heading_and_wait_advances_time():
    config = replace(easy_config(), traffic_lights=LightConfig(random_offset=False))
    env = TrafficEnv(config)
    fixed(env, heading=Heading.EAST.value)
    for _ in range(3):
        _, _, _, _, info = env.step(Action.LEFT)
        assert info["event"] == "red_light"
        assert env.vehicle.position == (2, 2) and env.vehicle.heading == Heading.EAST
    assert env._observation()[8] == 1
    env.step(Action.LEFT)
    assert env.vehicle.position == (2, 1)
    assert env.vehicle.heading == Heading.NORTH


def test_signal_period():
    lights = TrafficLights(LightConfig(random_offset=False), 7, 6, 2)
    assert [lights.green(1, 1, 0, t) for t in range(7)] == [True, True, True, False, False, False, True]
    assert all(lights.green(1, 1, 0, t) != lights.green(1, 1, 1, t) for t in range(20))


def test_occupied_outgoing_road_blocks_without_turning():
    env = TrafficEnv(easy_config())
    fixed(env)
    env.flow.occupied[2, 2, Heading.WEST] = True
    _, reward, _, _, info = env.step(Action.LEFT)
    assert info["event"] == "blocked" and info["blocked_attempts"] == 1
    assert env.vehicle.position == (2, 2) and env.vehicle.heading == Heading.NORTH
    assert reward == pytest.approx(-2 + .05 * .5 * 7)


def test_markov_extremes_and_nonexistent_roads():
    network = RoadNetwork(7, 6)
    flow = TrafficFlow(FlowConfig(1, 1, 0), network.valid, 1)
    flow.advance()
    np.testing.assert_array_equal(flow.occupied, network.valid)
    flow.advance()
    assert not flow.occupied.any()


def test_observation_order_bounds_and_remote_state_privacy():
    env = TrafficEnv(easy_config())
    obs, info = fixed(env, start=(3, 2), target=(6, 5), heading=1)
    env.flow.occupied[2, 3, 0] = True
    env.flow.occupied[2, 3, 1] = True
    obs = env._observation()
    np.testing.assert_allclose(obs, [.5, .4, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1])
    assert obs.dtype == np.float32 and obs.shape == (12,)
    env.flow.occupied[5, 0, 0] = True
    env.lights.offsets[5, 0] = 5
    np.testing.assert_array_equal(obs, env._observation())
    assert not ({"scenario", "occupied", "offsets", "traffic_seed", "signal_seed", "snapshot"} & info.keys())
    snapshot = env.get_snapshot()
    snapshot["occupied"][2][3][0] = False
    snapshot["path"].append((0, 0))
    assert env.flow.occupied[2, 3, 0] and len(env.path) == 1


def test_success_reward_and_lifecycle():
    env = TrafficEnv(easy_config(max_steps=1))
    with pytest.raises(RuntimeError):
        env.step(0)
    fixed(env, target=(2, 1))
    _, reward, terminated, truncated, info = env.step(Action.STRAIGHT)
    assert terminated and not truncated
    assert reward == pytest.approx(29.5)
    assert info["success"] and info["distance_travelled"] == 1
    with pytest.raises(RuntimeError):
        env.step(0)


def test_time_limit_keeps_bootstrap_potential():
    env = TrafficEnv(easy_config(max_steps=1))
    fixed(env)
    _, reward, terminated, truncated, _ = env.step(0)
    assert truncated and not terminated
    assert reward == pytest.approx(-1 + .05 * .5 * 7)


def test_same_seed_same_external_traffic_despite_different_actions():
    config = EnvironmentConfig(max_steps=80)
    a, b = TrafficEnv(config), TrafficEnv(config)
    np.testing.assert_array_equal(a.reset(seed=102)[0], b.reset(seed=102)[0])
    assert a.scenario == b.scenario
    for _ in range(30):
        if b.terminated or b.truncated:
            break
        a.step(0)
        b.step(3)
        np.testing.assert_array_equal(a.flow.occupied, b.flow.occupied)
        np.testing.assert_array_equal(a.lights.offsets, b.lights.offsets)


def test_reset_and_recorded_replay(tmp_path):
    env = TrafficEnv()
    env.reset(seed=42)
    initial = env.get_snapshot()
    recorder = TrajectoryRecorder(env)
    for action in [0, 1, 2, 3] * 6:
        result = env.step(action)
        recorder.append(env, action, result)
        if result[2] or result[3]:
            break
    path = tmp_path / "trajectory.json"
    recorder.save(path)
    data = load_trajectory(path)
    assert verify_trajectory(data) == len(data["transitions"])
    env.reset(seed=42)
    assert env.get_snapshot() == initial
    data["transitions"][0]["reward"] += 1
    with pytest.raises(ValueError, match="step 1"):
        verify_trajectory(data)


def test_manual_easy_route_reaches_target():
    env = TrafficEnv(easy_config())
    fixed(env, start=(0, 5), target=(6, 0), heading=1)
    for action in [3] * 6 + [1] + [3] * 4:
        _, _, terminated, truncated, _ = env.step(action)
    assert terminated and not truncated and env.elapsed_steps == 11
    assert env.vehicle.position == (6, 0)


def test_default_file_and_documented_five_step_tutorial():
    root = Path(__file__).resolve().parents[1]
    assert load_config(root / "configs/environment.yaml") == EnvironmentConfig()
    env = TrafficEnv(load_config(root / "configs/manual_easy.yaml"))
    env.reset(seed=42)
    for action in [1, 3, 3, 3, 1]:
        env.step(action)
    assert env.terminated and env.elapsed_steps == 5


def test_custom_road_topology_affects_actions():
    grid = RoadNetwork(7, 6)
    removed = ((2, 1), (2, 2))
    edges = tuple(e for e in grid.edges if e != removed)
    env = TrafficEnv(easy_config(edges=edges))
    fixed(env)
    assert len(env.network.edges) == 70
    assert not env.action_mask()[Action.STRAIGHT]
    _, _, _, _, info = env.step(Action.STRAIGHT)
    assert info["event"] == "invalid"
    assert env.vehicle.position == (2, 2)


@pytest.mark.parametrize("kwargs", [{"width": 1}, {"max_steps": 0}, {"height": 2.5}])
def test_invalid_config(kwargs):
    with pytest.raises(ValueError):
        EnvironmentConfig(**kwargs)


def test_invalid_scenario():
    env = TrafficEnv()
    with pytest.raises(ValueError):
        fixed(env, start=(9, 9))
    with pytest.raises(ValueError):
        fixed(env, start=(6, 5))


def test_gymnasium_checker_when_installed():
    pytest.importorskip("gymnasium", reason="Optional Gymnasium package is not installed")
    from gymnasium.utils.env_checker import check_env
    from agrp.envs.gym_adapter import GymTrafficEnv
    env = GymTrafficEnv()
    try:
        check_env(env, skip_render_check=True)
    finally:
        env.close()
