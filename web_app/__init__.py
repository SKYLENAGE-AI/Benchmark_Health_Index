"""BHI Daily Engineering Platform backend package.

This package wraps the original research code base
(``main.py`` / ``src/`` / ``config/``) without modifying it and exposes a
production-grade service layer:

* :mod:`web_app.scraper`      – multi-source daily benchmark scraping engine
* :mod:`web_app.bhi_service`  – BHI computation & multi snapshot data service
* :mod:`web_app.scheduler`    – daily APScheduler based job scheduler
* :mod:`web_app.server`       – FastAPI HTTP layer (REST API + static mount)

All runtime artefacts live under ``data/`` (``data/input/benchmark_matrix.csv``,
``data/output/snapshots/`` and ``data/bhi_platform.db``).
"""

__version__ = "1.0.0"
__all__ = ["scraper", "bhi_service", "scheduler", "server"]