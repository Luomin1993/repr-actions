import torch
from .heuristics import RandomAgent, GreedyAgent, ShortestPathAgent
from .q_learning import QLearningAgent
from .neural import AGRPAgent, DQNAgent, MCPGAgent

AGENTS = {"agrp": AGRPAgent, "dqn": DQNAgent, "mcpg": MCPGAgent, "q_learning": QLearningAgent,
          "random": RandomAgent, "greedy": GreedyAgent, "shortest_path": ShortestPathAgent}


def make_agent(method, environment, model_config, training_config, seed):
    if method not in AGENTS:
        raise ValueError(f"Unknown agent: {method}")
    # Initialization does not consume an unrelated caller's global CPU RNG state.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        agent = AGENTS[method](environment, model_config, training_config, seed)
    agent.method = method
    return agent
