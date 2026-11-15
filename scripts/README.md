# Scripts (to be written; one per milestone)

| Script | Milestone | Runs on |
|---|---|---|
| `download_itch.py` | M0 | 48-core box |
| `select_stocks.py` | M2 | 48-core box |
| `build_books.py` | M3 | 48-core box (one process per day, then a pool over stock-days) |
| `push_hf.py` / `pull_hf.py` | M4 | box / GPU machine |
| `train.py` | M5–M6 | GPU (one stock × representation per call; a launcher runs ~6 at once) |
| `evaluate.py` | M7 | CPU |
| `analyse.py` | M8 | CPU |

Every script supports a tiny mode (`--stocks AAPL --limit-messages 1e6 --max-epochs 1`) and prints its runtime.
