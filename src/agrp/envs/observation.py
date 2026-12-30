import numpy as np


def observe(vehicle, network, lights, flow, time):
    x, y, h = vehicle.x, vehicle.y, int(vehicle.heading)
    obs = np.zeros(12, dtype=np.float32)
    obs[:4] = (x / (network.width - 1), y / (network.height - 1),
               vehicle.target_x / (network.width - 1), vehicle.target_y / (network.height - 1))
    obs[4 + h] = 1
    obs[8] = lights.green(x, y, h, time)
    obs[9:] = flow.occupied[y, x, [(h - 1) % 4, (h + 1) % 4, h]]
    return obs
