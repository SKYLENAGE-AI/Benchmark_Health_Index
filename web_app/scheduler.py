"""Daily scraping scheduler for the BHI engineering platform.

Wraps :mod:`apscheduler` (``BackgroundScheduler``) with a persistent schedule
configuration stored in the platform SQLite database, so that both the REST API
and a fresh process restart see the same daily plan.
"""

from __future__ import annotations

import threading
import time
from datetime import datetime, timezone
from typing import Any

from apscheduler.schedulers.background import BackgroundScheduler
from apscheduler.triggers.cron import CronTrigger

from . import catalog, scraper

JOB_ID = "bhi_daily_scrape"
STATE_KEY = "scrape_schedule"

_SCHEDULER: BackgroundScheduler | None = None
_LOCK = threading.RLock()


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _cron_expression(hour: int, minute: int) -> str:
    return f"{int(minute)} {int(hour)} * * *"


# --------------------------------------------------------------------------- #
# Configuration persistence
# --------------------------------------------------------------------------- #
def get_schedule_config() -> dict[str, Any]:
    stored = scraper.get_state(STATE_KEY, {}) or {}
    config = dict(catalog.DEFAULT_SCHEDULE)
    if isinstance(stored, dict):
        config.update({k: stored[k] for k in catalog.DEFAULT_SCHEDULE if k in stored})
    config["cron_hour"] = int(config.get("cron_hour", 2)) % 24
    config["cron_minute"] = int(config.get("cron_minute", 0)) % 60
    config["enabled"] = bool(config.get("enabled", True))
    config["timezone"] = str(config.get("timezone", "UTC")) or "UTC"
    config["cron_expression"] = _cron_expression(config["cron_hour"], config["cron_minute"])
    return config


def save_schedule_config(config: dict[str, Any]) -> dict[str, Any]:
    stored = get_schedule_config()
    stored.update({k: config[k] for k in catalog.DEFAULT_SCHEDULE if k in config})
    scraper.set_state(STATE_KEY, stored)
    return stored


# --------------------------------------------------------------------------- #
# Job execution
# --------------------------------------------------------------------------- #
def run_scheduled_scrape() -> dict[str, Any]:
    """Executed by APScheduler at the configured daily time."""
    started = _now_iso()
    try:
        result = scraper.run_daily_scrape(trigger="scheduler")
    except Exception as exc:  # noqa: BLE001 – never let the scheduler die
        result = {"job_id": None, "status": "failed", "errors": [f"{type(exc).__name__}: {exc}"]}
    record = {
        "finished_at": _now_iso(),
        "started_at": started,
        "job_id": result.get("job_id"),
        "status": result.get("status"),
    }
    scraper.set_state("last_scheduler_run", record)
    return result


def trigger_now(background: bool = False) -> Any:
    """Trigger the scrape pipeline immediately (synchronously by default)."""
    if not background:
        return scraper.run_daily_scrape(trigger="manual")
    thread = threading.Thread(target=scraper.run_daily_scrape,
                              kwargs={"trigger": "manual-background"}, daemon=True)
    thread.start()
    return {"status": "started", "mode": "background"}


# --------------------------------------------------------------------------- #
# Scheduler lifecycle
# --------------------------------------------------------------------------- #
def get_scheduler() -> BackgroundScheduler:
    global _SCHEDULER
    with _LOCK:
        if _SCHEDULER is None:
            _SCHEDULER = BackgroundScheduler(
                timezone="UTC",
                job_defaults={"coalesce": True, "max_instances": 1, "misfire_grace_time": 3600},
            )
        return _SCHEDULER


def start_scheduler() -> BackgroundScheduler:
    scheduler = get_scheduler()
    with _LOCK:
        if not scheduler.running:
            scheduler.start()
    apply_schedule()
    return scheduler


def shutdown_scheduler(wait: bool = False) -> None:
    global _SCHEDULER
    with _LOCK:
        if _SCHEDULER is not None and _SCHEDULER.running:
            _SCHEDULER.shutdown(wait=wait)
        _SCHEDULER = None


def apply_schedule(config: dict[str, Any] | None = None) -> dict[str, Any]:
    """(Re)register the daily cron job from the persisted configuration."""
    config = config or get_schedule_config()
    scheduler = get_scheduler()
    with _LOCK:
        if scheduler.get_job(JOB_ID):
            scheduler.remove_job(JOB_ID)
        if not config.get("enabled", True):
            return {"registered": False, "reason": "disabled"}
        trigger = CronTrigger(
            hour=int(config["cron_hour"]),
            minute=int(config["cron_minute"]),
            timezone=config.get("timezone", "UTC"),
        )
        scheduler.add_job(run_scheduled_scrape, trigger, id=JOB_ID, name="BHI 每日扒取", replace_existing=True)
        if not scheduler.running:
            scheduler.start()
    return {"registered": True, "next_run_time": get_next_run_time()}


def get_next_run_time() -> str | None:
    scheduler = _SCHEDULER
    if scheduler is None or not scheduler.running:
        return None
    job = scheduler.get_job(JOB_ID)
    if job is None or job.next_run_time is None:
        return None
    return job.next_run_time.astimezone(timezone.utc).isoformat(timespec="seconds")


def update_schedule(payload: dict[str, Any]) -> dict[str, Any]:
    """API entry point: change the daily plan (hour/minute/enabled)."""
    current = get_schedule_config()
    changed = False
    if "cron_hour" in payload and payload["cron_hour"] is not None:
        hour = int(payload["cron_hour"])
        if not 0 <= hour <= 23:
            raise ValueError("cron_hour must be within 0..23")
        current["cron_hour"] = hour
        changed = True
    if "cron_minute" in payload and payload["cron_minute"] is not None:
        minute = int(payload["cron_minute"])
        if not 0 <= minute <= 59:
            raise ValueError("cron_minute must be within 0..59")
        current["cron_minute"] = minute
        changed = True
    if "enabled" in payload and payload["enabled"] is not None:
        current["enabled"] = bool(payload["enabled"])
        changed = True
    if "timezone" in payload and payload["timezone"]:
        current["timezone"] = str(payload["timezone"])
        changed = True
    if changed:
        current = save_schedule_config(current)
        apply_schedule(current)
    return get_schedule()


def get_schedule() -> dict[str, Any]:
    config = get_schedule_config()
    scheduler = _SCHEDULER
    next_run = get_next_run_time()
    last_run = scraper.get_state("last_scheduler_run", None)
    return {
        **config,
        "running": bool(scheduler and scheduler.running),
        "job_registered": bool(scheduler and scheduler.get_job(JOB_ID)),
        "next_run_time": next_run,
        "last_scheduler_run": last_run,
        "cst_equivalent": f"{config['cron_hour']:02d}:{config['cron_minute']:02d} CST"
        f" ({(config['cron_hour'] + 8) % 24:02d}:{config['cron_minute']:02d})",
        "jobs": [
            {
                "id": job.id,
                "name": job.name,
                "next_run_time": job.next_run_time.astimezone(timezone.utc).isoformat(timespec="seconds")
                if job.next_run_time else None,
            }
            for job in (scheduler.get_jobs() if scheduler else [])
        ],
    }


__all__ = [
    "start_scheduler",
    "shutdown_scheduler",
    "get_schedule",
    "update_schedule",
    "trigger_now",
    "run_scheduled_scrape",
    "get_next_run_time",
    "apply_schedule",
]