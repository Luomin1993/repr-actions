import os
from pathlib import Path
import subprocess
import sys
import pytest
from agrp.cli import main
from agrp.recording import load_trajectory, verify_trajectory


def test_manual_controls_recording_reset_and_replay(tmp_path, monkeypatch):
    pygame = pytest.importorskip("pygame")
    monkeypatch.setenv("SDL_VIDEODRIVER", "dummy")
    key = lambda k: pygame.event.Event(pygame.KEYDOWN, key=k, mod=0)
    sequence = iter([
        [key(pygame.K_UP)], [key(pygame.K_DOWN)],
        [key(pygame.K_TAB), key(pygame.K_SPACE), key(pygame.K_n)],
        [key(pygame.K_v), key(pygame.K_p), key(pygame.K_F12)],
        [key(pygame.K_r)],
        [pygame.event.Event(pygame.MOUSEBUTTONDOWN, button=1, pos=(1100, 683))],
        [pygame.event.Event(pygame.QUIT)],
    ])
    monkeypatch.setattr(pygame.event, "get", lambda: next(sequence, [pygame.event.Event(pygame.QUIT)]))
    main(["demo", "--output", str(tmp_path), "--interval", "100"])
    run, = tmp_path.iterdir()
    recordings = sorted(run.glob("episode_*.json"))
    assert len(recordings) == 2
    first, second = (load_trajectory(p) for p in recordings)
    assert verify_trajectory(first) == 3
    assert verify_trajectory(second) == 1
    assert first["transitions"][0]["action"] == 3
    assert second["transitions"][0]["action"] == 0
    assert len(list(run.glob("screenshot_*.png"))) == 1
    sequence = iter([[key(pygame.K_RIGHT)], [key(pygame.K_LEFT)], [key(pygame.K_SPACE)],
                     [key(pygame.K_r)], [pygame.event.Event(pygame.QUIT)]])
    main(["replay", str(recordings[0])])


def test_benchmark_entire_process_does_not_import_pygame(tmp_path):
    source = Path(__file__).resolve().parents[1] / "src"
    code = "from agrp.cli import main; import sys; main(['benchmark','--episodes','3','--output',sys.argv[1]]); assert 'pygame' not in sys.modules"
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path)],
                            env=dict(os.environ, PYTHONPATH=str(source)),
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    run, = tmp_path.iterdir()
    assert (run / "episodes.csv").exists()
    assert (run / "scenarios.json").exists()
