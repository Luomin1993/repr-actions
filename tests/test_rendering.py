import os
import subprocess
import sys
from pathlib import Path
import numpy as np
import pytest
from agrp import TrafficEnv


def test_headless_never_imports_pygame_or_loads_assets():
    code = "from agrp import TrafficEnv; import sys; e=TrafficEnv(); e.reset(seed=1); e.step(0); assert 'pygame' not in sys.modules"
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1] / "src"))
    subprocess.run([sys.executable, "-c", code], env=env, check=True, capture_output=True)


def test_rendered_and_headless_transitions_identical(tmp_path):
    pytest.importorskip("pygame")
    a, b = TrafficEnv(), TrafficEnv(render_mode="rgb_array", assets_dir=tmp_path)
    a.reset(seed=81)
    b.reset(seed=81)
    try:
        frame = b.render()
        assert frame.shape == (800, 1280, 3) and frame.dtype == np.uint8
        assert frame.std() > 10
        assert b._renderer.assets.problems  # missing PNGs really exercised fallback
        for action in [0, 1, 2, 3] * 3:
            if a.terminated or a.truncated:
                break
            ra, rb = a.step(action), b.step(action)
            np.testing.assert_array_equal(ra[0], rb[0])
            assert ra[1:4] == rb[1:4]
            b.render()
            assert a.get_snapshot() == b.get_snapshot()
    finally:
        a.close()
        b.close()


def test_supplied_assets_and_human_window_event_loop(tmp_path, monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    from agrp.rendering.renderer import TrafficRenderer
    env = TrafficEnv()
    env.reset(seed=42)
    renderer = TrafficRenderer(human=True)
    try:
        renderer.render(env.get_snapshot())
        assert not renderer.assets.problems
        pygame.event.post(pygame.event.Event(pygame.KEYDOWN, key=pygame.K_UP))
        assert any(e.type == pygame.KEYDOWN and e.key == pygame.K_UP for e in pygame.event.get())
        path = tmp_path / "frame.png"
        renderer.save(path)
        assert path.stat().st_size > 10000
    finally:
        renderer.close()
