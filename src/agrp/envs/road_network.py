import numpy as np
from .vehicle import DELTAS


class RoadNetwork:
    """Undirected topology with directed outgoing occupancy slots [y, x, heading]."""

    def __init__(self, width, height, edges=None):
        self.width, self.height = width, height
        self.valid = np.zeros((height, width, 4), dtype=bool)
        if edges is None:
            edges = [((x, y), (x + dx, y + dy))
                     for y in range(height) for x in range(width)
                     for dx, dy in ((1, 0), (0, 1))
                     if x + dx < width and y + dy < height]
        unique = set()
        for edge in edges:
            if len(edge) != 2:
                raise ValueError("Each edge must have two endpoints")
            a, b = tuple(edge[0]), tuple(edge[1])
            if not self.contains(a) or not self.contains(b):
                raise ValueError("Edge endpoint outside grid")
            delta = b[0] - a[0], b[1] - a[1]
            if delta not in DELTAS:
                raise ValueError("Only adjacent orthogonal grid edges are supported")
            h = DELTAS.index(delta)
            self.valid[a[1], a[0], h] = True
            self.valid[b[1], b[0], (h + 2) % 4] = True
            unique.add(tuple(sorted((a, b))))
        self.edges = tuple(sorted(unique))
        seen, pending = {(0, 0)}, [(0, 0)]
        while pending:
            x, y = pending.pop()
            for h, (dx, dy) in enumerate(DELTAS):
                nxt = x + dx, y + dy
                if self.valid[y, x, h] and nxt not in seen:
                    seen.add(nxt)
                    pending.append(nxt)
        if len(seen) != width * height:
            raise ValueError("Road network must connect all grid intersections")

    def contains(self, point):
        return (len(point) == 2 and all(isinstance(v, (int, np.integer)) and not isinstance(v, bool) for v in point)
                and 0 <= point[0] < self.width and 0 <= point[1] < self.height)
