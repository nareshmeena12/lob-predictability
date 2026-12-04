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
    assert cfg["paths"]["runs"] == ROOT / "results" / "full" / "runs"


def test_colab_split_roots():
    cfg = load_config(runtime="colab")
    assert cfg["paths"]["books"].as_posix() == "/content/data/data/books"
    assert cfg["paths"]["runs"].as_posix() == \
        "/content/drive/MyDrive/lob-predictability/results/full/runs"


def test_overrides_and_fresh_dicts():
    a = load_config(overrides={"train.max_epochs": 1})
    b = load_config()
    assert a["train"]["max_epochs"] == 1 and b["train"]["max_epochs"] == 30


def test_bad_runtime():
    with pytest.raises(ValueError):
        load_config(runtime="nope")


def test_file_names():
    assert dl.file_prefix("2025-11-28") == "S112825"
    listing = ["S112825-v50.txt.gz", "S120825-v50.txt.gz", "S120825-v50.txt.done"]
    assert dl.resolve_names(["2025-12-08"], listing) == {"2025-12-08": "S120825-v50.txt.gz"}
    with pytest.raises(SystemExit):
        dl.resolve_names(["2025-12-09"], listing)
    listing += ["12302019.NASDAQ_ITCH50.gz", "01302020.NASDAQ_ITCH50.gz"]
    assert dl.resolve_names(["2019-12-30", "2020-01-30"], listing) == {
        "2019-12-30": "12302019.NASDAQ_ITCH50.gz", "2020-01-30": "01302020.NASDAQ_ITCH50.gz"}
    html = '<a href="S120825-v50.txt.gz">x</a><a href="12302019.NASDAQ_ITCH50.gz">y</a>'
    monkey = dl.re.findall(r"S\d{6}-v50[^\"<>/]*?\.gz|\d{8}\.NASDAQ_ITCH50\.gz", html)
    assert sorted(monkey) == ["12302019.NASDAQ_ITCH50.gz", "S120825-v50.txt.gz"]


def test_raw_path_either_naming(tmp_path):
    from lobpred.build import raw_path
    assert raw_path(tmp_path, "2025-12-08").name == "S120825-v50.txt.gz"      # default
    (tmp_path / "12302019.NASDAQ_ITCH50.gz").write_bytes(b"")
    assert raw_path(tmp_path, "2019-12-30").name == "12302019.NASDAQ_ITCH50.gz"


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


MINI = ROOT / "configs" / "mini.yaml"


def test_full_is_default_and_mini_fallback():
    full, mini = load_config(), load_config(MINI)
    assert full["plan"] == "full" and mini["plan"] == "mini"
    assert full["data"]["days"] == {"train": ["2025-11-28", "2025-12-08", "2025-12-09", "2025-12-10"],
                                    "val": ["2025-12-11"], "test": ["2025-12-12"]}
    assert (full["data"]["n_stocks"], full["selection"]["per_decile"]) == (20, 2)
    assert (full["train"]["train_downsample"], full["train"]["max_epochs"],
            full["train"]["patience"]) == (10, 30, 5)
    assert mini["data"]["days"] == {"train": ["2025-12-08"], "val": ["2025-12-09"],
                                    "test": ["2025-12-10"]}
    assert (mini["data"]["n_stocks"], mini["selection"]["per_decile"]) == (10, 1)
    assert (mini["train"]["train_downsample"], mini["train"]["max_epochs"],
            mini["train"]["patience"]) == (5, 15, 3)
    # inherited from default.yaml, merged key by key
    assert mini["labels"]["horizons"] == full["labels"]["horizons"]
    assert mini["train"]["lr"] == 0.01 and mini["data"]["levels"] == 10
    # results separated per plan, data shared
    assert mini["paths"]["runs"] != full["paths"]["runs"]
    assert mini["paths"]["books"] == full["paths"]["books"]
    assert mini["data"]["stocks_file"] != full["data"]["stocks_file"]


def test_extends_cycle(tmp_path):
    (tmp_path / "a.yaml").write_text("extends: b.yaml", encoding="utf-8")
    (tmp_path / "b.yaml").write_text("extends: a.yaml", encoding="utf-8")
    with pytest.raises(ValueError, match="cycle"):
        load_config(tmp_path / "a.yaml")


def test_half_day_session_full_plan():
    """2025-11-28 closes at 13:00: session 09:40-12:50 (last 10 min dropped), RTH 09:30-13:00."""
    from lobpred.build import hhmm_ns, rth_window, session_window
    cfg = load_config()
    assert "2025-11-28" in cfg["data"]["days"]["train"] and "2025-11-28" in cfg["data"]["half_days"]
    assert session_window(cfg, "2025-11-28") == (hhmm_ns("09:40"), hhmm_ns("12:50"))
    assert rth_window(cfg, "2025-11-28") == (hhmm_ns("09:30"), hhmm_ns("13:00"))
    for d in ["2025-12-08", "2025-12-11", "2025-12-12"]:
        assert session_window(cfg, d) == (hhmm_ns("09:40"), hhmm_ns("15:50"))
