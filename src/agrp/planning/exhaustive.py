"""Full shared-prefix action sequence search. No environment access is possible."""
from dataclasses import dataclass
import time
import numpy as np
import torch


@dataclass(frozen=True)
class Plan:
    action: int
    sequence: tuple
    value: float
    nodes: int
    leaves: int
    decision_ms: float
    tensor_bytes: int  # tracked live tensor payload estimate, not process RSS


class ExhaustivePlanner:
    def __init__(self, gamma=.95, max_nodes=100000):
        self.gamma, self.max_nodes = gamma, max_nodes

    @torch.inference_mode()
    def plan(self, model, observation, action_mask, horizon):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("horizon must be a positive integer")
        mask = np.asarray(action_mask, dtype=bool)
        if mask.shape != (4,) or not mask.any():
            raise ValueError("action_mask must have shape (4,) with at least one action")
        root_count = int(mask.sum())
        expected_nodes = sum(root_count * 4**d for d in range(horizon))
        if expected_nodes > self.max_nodes:
            raise ValueError("Exhaustive search exceeds max_nodes")
        device = next(model.parameters()).device
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        latent = model.encoder(torch.as_tensor(observation, dtype=torch.float32, device=device).reshape(1, 12))
        scores = torch.zeros(1, device=device)
        sequences = torch.empty((1, 0), dtype=torch.long, device=device)
        nodes, peak = 0, 0
        for depth in range(horizon):
            choices = torch.as_tensor(np.flatnonzero(mask) if depth == 0 else [0, 1, 2, 3], device=device)
            count = len(choices)
            actions = choices.repeat(len(latent))
            parents = latent.repeat_interleave(count, dim=0)
            predicted = model.transition(parents, actions)
            rewards = model.reward(parents, actions, predicted)
            next_scores = scores.repeat_interleave(count) + self.gamma**depth * rewards
            next_sequences = torch.cat((sequences.repeat_interleave(count, dim=0), actions[:, None]), dim=1)
            tensors = (latent, scores, sequences, choices, actions, parents, predicted, rewards, next_scores, next_sequences)
            peak = max(peak, sum(t.numel() * t.element_size() for t in tensors))
            latent, scores, sequences = predicted, next_scores, next_sequences
            nodes += len(actions)
        if not torch.isfinite(scores).all():
            raise FloatingPointError("Nonfinite latent rollout score; inspect model stability diagnostics")
        best = int(torch.argmax(scores).item())
        sequence = tuple(int(a) for a in sequences[best].tolist())
        value = float(scores[best].item())
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return Plan(sequence[0], sequence, value, nodes, len(scores),
                    (time.perf_counter() - start) * 1000, peak)
