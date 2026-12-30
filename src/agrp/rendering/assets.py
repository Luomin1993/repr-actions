from pathlib import Path
import pygame
from ..config import PROJECT_ROOT


class AssetStore:
    """Load lazily; never resize or rewrite the user's original images."""

    def __init__(self, root=None):
        self.root = Path(root) if root is not None else PROJECT_ROOT / "assets"
        self.originals = {}
        self.scaled = {}
        self.problems = {}

    def get(self, name, size, heading=0):
        key = name, tuple(size), int(heading)
        if key in self.scaled:
            return self.scaled[key]
        if name not in self.originals:
            try:
                self.originals[name] = pygame.image.load(str(self.root / name))
            except (FileNotFoundError, OSError, pygame.error) as exc:
                self.originals[name] = None
                self.problems[name] = str(exc)
        original = self.originals[name]
        if original is None:
            self.scaled[key] = None
        else:
            surface = pygame.transform.smoothscale(original, size)
            self.scaled[key] = pygame.transform.rotate(surface, -90 * int(heading))
        return self.scaled[key]
