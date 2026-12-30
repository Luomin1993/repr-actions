def reward_components(config, old_distance, new_distance, event, success):
    old_potential = -config.distance_weight * old_distance
    # Time limits are truncations, not absorbing terminal states: keep potential.
    new_potential = 0.0 if success else -config.distance_weight * new_distance
    return {
        "time": config.step_cost,
        "goal": config.goal_reward if success else 0.0,
        "rule": {"invalid": config.invalid_penalty, "red_light": config.red_light_penalty,
                 "blocked": config.blocked_penalty}.get(event, 0.0),
        "shaping": config.gamma * new_potential - old_potential,
    }
