import importlib.util
from pathlib import Path

import pytest

from lobpred.config import load_config

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("download_itch", ROOT / "scripts" / "download_itch.py")
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def test_local_paths_absolute():
    cfg = load_config(runtime="local")
    assert cfg["runtime"]["name"] == "local"
    assert cfg["paths"]["raw"] == ROOT / "data" / "raw"
    assert cfg["paths"]["runs"] == ROOT / "results" / "runs"


def test_colab_split_roots():
    cfg = load_config(runtime="colab")
    assert cfg["paths"]["books"].as_posix() == "/content/data/data/books"
    assert cfg["paths"]["runs"].as_posix() == \
        "/content/drive/MyDrive/lob-predictability/results/runs"


def test_overrides_and_fresh_dicts():
    a = load_config(overrides={"train.max_epochs": 1})
    b = load_config()
    assert a["train"]["max_epochs"] == 1 and b["train"]["max_epochs"] == 15


def test_bad_runtime():
    with pytest.raises(ValueError):
        load_config(runtime="nope")


def test_file_names():
    assert dl.file_prefix("2025-11-28") == "S112825"
    listing = ["S112825-v50.txt.gz", "S120825-v50.txt.gz", "S120825-v50.txt.done"]
    assert dl.resolve_names(["2025-12-08"], listing) == {"2025-12-08": "S120825-v50.txt.gz"}
    with pytest.raises(SystemExit):
        dl.resolve_names(["2025-12-09"], listing)


def test_resume(tmp_path, monkeypatch):
    payload = bytes(range(256)) * 100

    class Resp:
        def __init__(self, start):
            self.data, self.status = payload[start:], 206 if start else 200
        def read(self, n):
            out, self.data = self.data[:n], self.data[n:]
            return out
        def __enter__(self): return self
        def __exit__(self, *a): pass

    def fake_open(req, timeout):
        return Resp(int(req.headers["Range"].split("=")[1].rstrip("-")))

    monkeypatch.setattr(dl.urllib.request, "urlopen", fake_open)
    dest = tmp_path / "f.gz"
    assert dl.download("http://x/f.gz", dest, len(payload), limit_bytes=1000) is False
    assert (tmp_path / "f.gz.part").stat().st_size == 1000
    assert dl.download("http://x/f.gz", dest, len(payload)) is True
    assert dest.read_bytes() == payload and not (tmp_path / "f.gz.part").exists()
