import csv
import json
import mimetypes
import os
import queue
import random
import re
import sqlite3
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlparse

PROJECT_ROOT = Path(__file__).resolve().parent
REPORTS_DIR = PROJECT_ROOT / "reports"
STATIC_DIR = PROJECT_ROOT / "static"
FAVICON_PATH = STATIC_DIR / "dashboard" / "favicon.ico"
TEMPLATE_PATH = PROJECT_ROOT / "templates" / "dashboard.html"
TRAINING_STATE_PATH = PROJECT_ROOT / "data" / "training_state.json"
PERFORMANCE_REPORT_PATH = REPORTS_DIR / "dashboard_shadow_ledger_report.html"
MODEL_CHECKPOINT_PATH = PROJECT_ROOT / "data" / "checkpoints" / "best_mvp_model.pt"
SCALER_PATH = PROJECT_ROOT / "data" / "checkpoints" / "scaler.pkl"
FORFEIT_MODEL_PATH = PROJECT_ROOT / "data" / "checkpoints" / "forfeit_model.joblib"
CLEAN_MAPS_PATH = PROJECT_ROOT / "data" / "processed" / "clean_maps.parquet"
LIQUIPEDIA_ALIASES_PATH = PROJECT_ROOT / "data" / "liquipedia_team_aliases.csv"
LIQUIPEDIA_LINKS_PATH = PROJECT_ROOT / "data" / "liquipedia_links.json"
SCRAPER_STATE_PATH = PROJECT_ROOT / "data" / "scraper_state.json"
VENV_PYTHON_PATH = PROJECT_ROOT / "venv" / "Scripts" / "python.exe"
PROJECT_PYTHON = str(VENV_PYTHON_PATH if VENV_PYTHON_PATH.exists() else Path(sys.executable))


ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
SCRAPER_ITEM_RE = re.compile(r"\[(\d+)/(\d+)\]\s+(Scraping match|Predicting|Skipping):\s*(.+)")
SCRAPER_RESOLVED_RE = re.compile(r"Resolved (\d+)/(\d+) past matches")
SCRAPER_NEXT_RUN_RE = re.compile(r"Next update scheduled for (.+?) after")

DEFAULT_SCRAPER_SETTINGS = {
    "interval_hours": 2.0,
    "jitter_minutes": 30.0,
    "pages": 1,
    "count": None,
    "stage": "all",
}

# Conservative phase ranges based on one local timing run. The values are only
# used to keep dashboard progress moving between sparse pipeline log lines.
PHASE_ESTIMATES = {
    "starting": {"label": "Starting pipeline", "start": 0, "end": 2, "seconds": 3},
    "cleaning": {"label": "Cleaning raw data", "start": 2, "end": 4, "seconds": 5},
    "features": {"label": "Calculating features", "start": 4, "end": 8, "seconds": 12},
    "training_setup": {"label": "Preparing training data", "start": 8, "end": 12, "seconds": 8},
    "training": {"label": "Training model", "start": 12, "end": 96, "seconds": 260},
    "finalizing": {"label": "Finalizing artifacts", "start": 96, "end": 99, "seconds": 8},
    "completed": {"label": "Completed", "start": 100, "end": 100, "seconds": 1},
    "failed": {"label": "Failed", "start": 100, "end": 100, "seconds": 1},
    "idle": {"label": "Idle", "start": 0, "end": 0, "seconds": 1},
}

SCRAPER_PHASE_ESTIMATES = {
    "idle": {"label": "Idle", "start": 0, "end": 0, "seconds": 1},
    "starting": {"label": "Starting update pipeline", "start": 0, "end": 3, "seconds": 2},
    "completed_matches": {"label": "Scraping completed matches", "start": 3, "end": 38, "seconds": 90},
    "model_freshness": {"label": "Checking model freshness", "start": 38, "end": 42, "seconds": 4},
    "upcoming_matches": {"label": "Scraping upcoming matches and odds", "start": 42, "end": 82, "seconds": 120},
    "ledger": {"label": "Refreshing shadow ledger", "start": 82, "end": 98, "seconds": 35},
    "waiting": {"label": "Waiting for next loop pass", "start": 100, "end": 100, "seconds": 1},
    "completed": {"label": "Completed", "start": 100, "end": 100, "seconds": 1},
    "stopping": {"label": "Stopping", "start": 100, "end": 100, "seconds": 1},
    "stopped": {"label": "Stopped", "start": 100, "end": 100, "seconds": 1},
    "failed": {"label": "Failed", "start": 100, "end": 100, "seconds": 1},
}


class RetrainJob:
    def __init__(self):
        self.lock = threading.Lock()
        self.process = None
        self.thread = None
        self.status = "idle"
        self.progress = 0
        self.started_at = None
        self.finished_at = None
        self.returncode = None
        self.lines = []
        self.subscribers = []
        self.phase = "idle"
        self.phase_started_at = None
        self.phase_started_monotonic = None

    def snapshot(self):
        with self.lock:
            return {
                "status": self.status,
                "progress": self.estimated_progress_locked(),
                "phase": self.phase,
                "phase_label": PHASE_ESTIMATES.get(self.phase, PHASE_ESTIMATES["idle"])["label"],
                "started_at": self.started_at,
                "finished_at": self.finished_at,
                "returncode": self.returncode,
                "tail": self.lines[-80:],
            }

    def estimated_progress_locked(self):
        if self.status != "running":
            return self.progress

        estimate = PHASE_ESTIMATES.get(self.phase, PHASE_ESTIMATES["starting"])
        if not self.phase_started_monotonic:
            return max(self.progress, estimate["start"])

        elapsed = max(0, time.monotonic() - self.phase_started_monotonic)
        phase_fraction = min(elapsed / estimate["seconds"], 0.98)
        phase_progress = estimate["start"] + ((estimate["end"] - estimate["start"]) * phase_fraction)
        return int(max(self.progress, min(estimate["end"], phase_progress)))

    def set_phase_locked(self, phase):
        if phase == self.phase:
            return

        self.phase = phase
        self.phase_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.phase_started_monotonic = time.monotonic()
        estimate = PHASE_ESTIMATES.get(phase, PHASE_ESTIMATES["starting"])
        self.progress = max(self.progress, estimate["start"])

    def subscribe(self):
        subscriber = queue.Queue()
        with self.lock:
            self.subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber):
        with self.lock:
            if subscriber in self.subscribers:
                self.subscribers.remove(subscriber)

    def publish(self, event, payload):
        message = {"event": event, "payload": payload}
        with self.lock:
            subscribers = list(self.subscribers)
        for subscriber in subscribers:
            subscriber.put(message)

    def append_line(self, line):
        clean_line = ANSI_RE.sub("", line).strip()
        if not clean_line:
            return

        with self.lock:
            self.lines.append(clean_line)
            self.lines = self.lines[-400:]
            phase = infer_phase(clean_line)
            if phase:
                self.set_phase_locked(phase)
            floor = infer_progress_floor(clean_line)
            if floor is not None:
                self.progress = max(self.progress, floor)
            progress = self.estimated_progress_locked()
            phase_label = PHASE_ESTIMATES.get(self.phase, PHASE_ESTIMATES["idle"])["label"]

        self.publish("line", {"line": clean_line, "progress": progress, "phase": self.phase, "phase_label": phase_label})

    def start(self):
        with self.lock:
            if self.status == "running":
                return False

            self.status = "running"
            self.progress = 2
            self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.finished_at = None
            self.returncode = None
            self.lines = []
            self.phase = "starting"
            self.phase_started_at = self.started_at
            self.phase_started_monotonic = time.monotonic()

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            self.process = subprocess.Popen(
                [PROJECT_PYTHON, "-u", "pipeline.py"],
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            self.thread = threading.Thread(target=self._reader, daemon=True)
            self.thread.start()

        self.publish("status", self.snapshot())
        return True

    def _reader(self):
        process = self.process
        try:
            for line in process.stdout:
                self.append_line(line)
            returncode = process.wait()
        except Exception as exc:
            self.append_line(f"Dashboard server error while reading pipeline output: {exc}")
            returncode = 1

        with self.lock:
            self.returncode = returncode
            self.status = "completed" if returncode == 0 else "failed"
            self.progress = 100
            self.phase = "completed" if returncode == 0 else "failed"
            self.finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        self.publish("status", self.snapshot())


def default_scraper_counts():
    return {
        "completed_matches": {"current": 0, "total": None, "label": "Completed matches"},
        "upcoming_matches": {"current": 0, "total": None, "label": "Upcoming matches"},
        "ledger": {"current": 0, "total": None, "label": "Ledger matches"},
    }


def load_scraper_state():
    state = {}
    if SCRAPER_STATE_PATH.exists():
        try:
            with SCRAPER_STATE_PATH.open("r", encoding="utf-8") as handle:
                state = json.load(handle)
        except (OSError, json.JSONDecodeError):
            state = {}
    settings = DEFAULT_SCRAPER_SETTINGS | (state.get("settings") or {})
    last_times = {
        "completed_matches": None,
        "upcoming_matches": None,
        "ledger": None,
    }
    last_times.update(state.get("last_times") or {})
    return {"settings": settings, "last_times": last_times}


def write_scraper_state(settings, last_times):
    SCRAPER_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    SCRAPER_STATE_PATH.write_text(
        json.dumps({"settings": settings, "last_times": last_times}, indent=2),
        encoding="utf-8",
    )


def parse_optional_positive_int(value, default=None, minimum=1, maximum=200):
    if value in ("", None):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def parse_non_negative_float(value, default, maximum):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    return max(0.0, min(maximum, parsed))


class ScraperJob:
    def __init__(self):
        persisted = load_scraper_state()
        self.lock = threading.Lock()
        self.process = None
        self.thread = None
        self.status = "idle"
        self.mode = "once"
        self.progress = 0
        self.started_at = None
        self.finished_at = None
        self.returncode = None
        self.lines = []
        self.subscribers = []
        self.phase = "idle"
        self.phase_started_at = None
        self.phase_started_monotonic = None
        self.current_detail = "No scraper run started."
        self.next_run_at = None
        self.settings = persisted["settings"]
        self.last_times = persisted["last_times"]
        self.counts = default_scraper_counts()

    def snapshot(self):
        with self.lock:
            return self.snapshot_locked()

    def snapshot_locked(self):
        return {
            "status": self.status,
            "mode": self.mode,
            "progress": self.estimated_progress_locked(),
            "phase": self.phase,
            "phase_label": SCRAPER_PHASE_ESTIMATES.get(self.phase, SCRAPER_PHASE_ESTIMATES["idle"])["label"],
            "detail": self.current_detail,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "returncode": self.returncode,
            "next_run_at": self.next_run_at,
            "settings": self.settings,
            "last_times": self.last_times,
            "counts": self.counts,
            "tail": self.lines[-120:],
        }

    def estimated_progress_locked(self):
        if self.status != "running":
            return self.progress
        estimate = SCRAPER_PHASE_ESTIMATES.get(self.phase, SCRAPER_PHASE_ESTIMATES["starting"])
        if not self.phase_started_monotonic or estimate["start"] == estimate["end"]:
            return max(self.progress, estimate["start"])
        elapsed = max(0, time.monotonic() - self.phase_started_monotonic)
        phase_fraction = min(elapsed / estimate["seconds"], 0.92)
        phase_progress = estimate["start"] + ((estimate["end"] - estimate["start"]) * phase_fraction)
        return int(max(self.progress, min(estimate["end"], phase_progress)))

    def subscribe(self):
        subscriber = queue.Queue()
        with self.lock:
            self.subscribers.append(subscriber)
        return subscriber

    def unsubscribe(self, subscriber):
        with self.lock:
            if subscriber in self.subscribers:
                self.subscribers.remove(subscriber)

    def publish(self, event, payload):
        message = {"event": event, "payload": payload}
        with self.lock:
            subscribers = list(self.subscribers)
        for subscriber in subscribers:
            subscriber.put(message)

    def coerce_settings(self, request):
        settings = dict(self.settings)
        settings["interval_hours"] = parse_non_negative_float(
            request.get("interval_hours"), DEFAULT_SCRAPER_SETTINGS["interval_hours"], 24
        )
        settings["jitter_minutes"] = parse_non_negative_float(
            request.get("jitter_minutes"), DEFAULT_SCRAPER_SETTINGS["jitter_minutes"], 240
        )
        settings["pages"] = parse_positive_int(
            request.get("pages"), DEFAULT_SCRAPER_SETTINGS["pages"], minimum=1, maximum=20
        )
        settings["count"] = parse_optional_positive_int(request.get("count"), default=None, maximum=200)
        
        stage = request.get("stage")
        if stage in {"all", "scrape", "predict", "resolve"}:
            settings["stage"] = stage
        else:
            settings["stage"] = DEFAULT_SCRAPER_SETTINGS.get("stage", "all")
            
        return settings

    def start(self, mode, settings):
        with self.lock:
            if self.status in {"running", "stopping"}:
                return False

            self.status = "running"
            self.mode = mode
            self.progress = 1
            self.started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.finished_at = None
            self.returncode = None
            self.lines = []
            self.phase = "starting"
            self.phase_started_at = self.started_at
            self.phase_started_monotonic = time.monotonic()
            self.current_detail = "Starting update.py."
            self.next_run_at = None
            self.settings = settings
            self.counts = default_scraper_counts()
            write_scraper_state(self.settings, self.last_times)

            command = [PROJECT_PYTHON, "-u", "update.py", "--pages", str(settings["pages"]), "--no-open"]
            if settings.get("count") is not None:
                command.extend(["--matches", str(settings["count"])])
            
            stage = settings.get("stage", "all")
            command.extend(["--stage", stage])

            if mode == "once":
                command.append("--run-once")
            else:
                command.extend(
                    [
                        "--interval-hours",
                        str(settings["interval_hours"]),
                        "--jitter-minutes",
                        str(settings["jitter_minutes"]),
                    ]
                )

            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            self.process = subprocess.Popen(
                command,
                cwd=PROJECT_ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                env=env,
            )
            self.thread = threading.Thread(target=self._reader, daemon=True)
            self.thread.start()

        self.publish("status", self.snapshot())
        return True

    def stop(self):
        with self.lock:
            if self.status != "running" or self.process is None:
                return False
            self.status = "stopping"
            self.phase = "stopping"
            self.current_detail = "Stopping scraper loop."
            process = self.process

        process.terminate()
        self.publish("status", self.snapshot())
        return True

    def set_phase_locked(self, phase, detail=None):
        if phase != self.phase:
            self.mark_phase_completed_locked(self.phase)
            self.phase = phase
            self.phase_started_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            self.phase_started_monotonic = time.monotonic()
            estimate = SCRAPER_PHASE_ESTIMATES.get(phase, SCRAPER_PHASE_ESTIMATES["starting"])
            if phase == "completed_matches":
                self.counts = default_scraper_counts()
                self.next_run_at = None
                self.progress = estimate["start"]
            elif phase == "waiting":
                self.progress = 100
            else:
                self.progress = max(self.progress, estimate["start"])
        if detail:
            self.current_detail = detail

    def mark_phase_completed_locked(self, phase):
        now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        if phase == "completed_matches":
            self.last_times["completed_matches"] = now
        elif phase == "upcoming_matches":
            self.last_times["upcoming_matches"] = now
        elif phase == "ledger":
            self.last_times["ledger"] = now
        else:
            return
        write_scraper_state(self.settings, self.last_times)

    def update_count_locked(self, key, current=None, total=None):
        item = self.counts[key]
        if total is not None:
            item["total"] = total
        if current is not None:
            item["current"] = current
        estimate = SCRAPER_PHASE_ESTIMATES.get(key)
        if estimate and item["total"]:
            ratio = max(0, min(1, item["current"] / item["total"]))
            self.progress = max(self.progress, int(estimate["start"] + ((estimate["end"] - estimate["start"]) * ratio)))

    def append_line(self, line):
        clean_line = ANSI_RE.sub("", line).strip()
        if not clean_line:
            return

        with self.lock:
            self.lines.append(clean_line)
            self.lines = self.lines[-500:]
            infer_scraper_progress(self, clean_line)
            snapshot = self.snapshot_locked()

        self.publish("line", {"line": clean_line, "snapshot": snapshot})

    def _reader(self):
        process = self.process
        try:
            for line in process.stdout:
                self.append_line(line)
            returncode = process.wait()
        except Exception as exc:
            self.append_line(f"Dashboard server error while reading update output: {exc}")
            returncode = 1

        with self.lock:
            self.returncode = returncode
            self.finished_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if self.status == "stopping":
                self.status = "stopped"
                self.phase = "stopped"
                self.current_detail = "Scraper loop stopped."
            else:
                self.status = "completed" if returncode == 0 else "failed"
                self.phase = "completed" if returncode == 0 else "failed"
                self.current_detail = "Update pipeline completed." if returncode == 0 else "Update pipeline failed."
                if returncode == 0:
                    stage = self.settings.get("stage", "all")
                    if stage == "scrape":
                        self.mark_phase_completed_locked("completed_matches")
                    elif stage == "predict":
                        self.mark_phase_completed_locked("upcoming_matches")
                    elif stage == "resolve":
                        self.mark_phase_completed_locked("ledger")
                    else: # "all"
                        self.mark_phase_completed_locked("ledger")
            self.progress = 100
            self.process = None
            snapshot = self.snapshot_locked()

        self.publish("status", snapshot)


retrain_job = RetrainJob()
scraper_job = ScraperJob()
playground_lock = threading.Lock()
playground_predictor_cache = {"signature": None, "ctx": None}
playground_forfeit_cache = {"signature": None, "ctx": None}


def infer_phase(line):
    lowered = line.lower()
    if "phase 1" in lowered or "cleaning" in lowered:
        return "cleaning"
    if "phase 2" in lowered or "feature engineering" in lowered:
        return "features"
    if "applying data mirroring" in lowered or "split sizes" in lowered or "scaler saved" in lowered:
        return "training_setup"
    if "starting ensemble training" in lowered or "training seed" in lowered or "epoch" in lowered:
        return "training"
    if "ensemble test averages" in lowered or "best model globally" in lowered:
        return "finalizing"
    if "phase 3" in lowered or "training" in lowered:
        return "training_setup"
    return None


def infer_progress_floor(line):
    lowered = line.lower()
    if "clean_maps.parquet" in lowered:
        return 4
    if "features.parquet" in lowered or "reduced features saved" in lowered:
        return 8
    if "scaler.pkl" in lowered or "scaler saved" in lowered:
        return 12
    if "training seed 2" in lowered:
        return 29
    if "training seed 3" in lowered:
        return 46
    if "training seed 4" in lowered:
        return 62
    if "training seed 5" in lowered:
        return 79
    if "best_mvp_model.pt" in lowered or "best model globally" in lowered:
        return 97
    if "completed successfully" in lowered:
        return 100
    if "pipeline failed" in lowered:
        return 100
    return None


def infer_scraper_progress(job, line):
    lowered = line.lower()

    if "=== scraping recent matches ===" in lowered:
        job.set_phase_locked("completed_matches", "Scanning HLTV result pages for completed matches.")
        return

    if "=== model freshness ===" in lowered:
        job.set_phase_locked("model_freshness", "Checking how far the model is behind the raw match data.")
        return

    if "=== running predictions with report ===" in lowered:
        job.set_phase_locked("upcoming_matches", "Fetching upcoming matches and bookmaker odds.")
        return

    if "=== refreshing shadow ledger ===" in lowered:
        job.set_phase_locked("ledger", "Resolving completed shadow ledger matches.")
        return

    if "loaded " in lowered and "already scraped matches" in lowered:
        job.current_detail = line
        return

    match = re.search(r"Found (\d+) total new matches", line)
    if match:
        total = int(match.group(1))
        job.update_count_locked("completed_matches", current=0, total=total)
        job.current_detail = f"Found {total} completed matches to scrape."
        return

    match = re.search(r"Preparing to scrape details for (\d+) matches", line)
    if match:
        total = int(match.group(1))
        job.update_count_locked("completed_matches", current=0, total=total)
        job.current_detail = f"Found {total} completed matches to scrape."
        return

    if "no new matches found to scrape" in lowered:
        job.update_count_locked("completed_matches", current=0, total=0)
        job.current_detail = "No new completed matches found."
        return

    item = SCRAPER_ITEM_RE.search(line)
    if item:
        current = int(item.group(1))
        total = int(item.group(2))
        action = item.group(3).lower()
        subject = item.group(4)
        if "scraping match" in action:
            job.set_phase_locked("completed_matches")
            job.update_count_locked("completed_matches", current=current, total=total)
            job.current_detail = f"Scraping completed match {current}/{total}: {subject}"
        else:
            job.set_phase_locked("upcoming_matches")
            job.update_count_locked("upcoming_matches", current=current, total=total)
            verb = "Skipping" if action == "skipping" else "Predicting"
            job.current_detail = f"{verb} upcoming match {current}/{total}: {subject}"
        return

    if "batch complete" in lowered:
        total = job.counts["completed_matches"]["total"]
        if total is not None:
            job.update_count_locked("completed_matches", current=total, total=total)
        job.current_detail = "Completed match scrape finished."
        return

    match = re.search(r"Found (\d+) matches\. Starting predictions", line)
    if match:
        total = int(match.group(1))
        job.update_count_locked("upcoming_matches", current=0, total=total)
        job.current_detail = f"Predicting {total} upcoming matches."
        return

    if "no matches found to predict" in lowered:
        job.update_count_locked("upcoming_matches", current=0, total=0)
        job.current_detail = "No upcoming matches found to predict."
        return

    if "automation complete" in lowered:
        total = job.counts["upcoming_matches"]["total"]
        if total is not None:
            job.update_count_locked("upcoming_matches", current=total, total=total)
        job.current_detail = "Upcoming match scrape and predictions finished."
        return

    match = re.search(r"Resolving (\d+) past matches", line)
    if match:
        total = int(match.group(1))
        job.update_count_locked("ledger", current=0, total=total)
        job.current_detail = f"Updating ledger for {total} completed matches."
        return

    if "no matches ready to resolve" in lowered or "no pending shadow bets" in lowered:
        job.update_count_locked("ledger", current=0, total=0)
        job.current_detail = "No ledger matches ready to refresh."
        return

    if "resolved from canonical data" in lowered or "resolved from hltv" in lowered:
        current = job.counts["ledger"]["current"] + 1
        total = job.counts["ledger"]["total"]
        job.update_count_locked("ledger", current=current, total=total)
        if total:
            job.current_detail = f"Updating ledger match {current}/{total}."
        else:
            job.current_detail = f"Updating ledger match {current}."
        return

    match = SCRAPER_RESOLVED_RE.search(line)
    if match:
        current = int(match.group(1))
        total = int(match.group(2))
        job.update_count_locked("ledger", current=current, total=total)
        job.current_detail = f"Ledger refresh finished: {current}/{total} matches resolved."
        return

    match = SCRAPER_NEXT_RUN_RE.search(line)
    if match:
        job.next_run_at = match.group(1).strip()
        job.set_phase_locked("waiting", f"Next loop pass scheduled for {job.next_run_at}.")
        return


def read_json(path):
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def normalize_training_state(state):
    if not isinstance(state, dict):
        return {}

    normalized = dict(state)
    map_counts = normalized.get("map_popularity") or normalized.get("top_maps")
    if isinstance(map_counts, dict):
        from model.veto_sim import MAP_POOL

        active_map_counts = {
            map_name: int(map_counts.get(map_name, 0))
            for map_name in sorted(MAP_POOL, key=lambda name: map_counts.get(name, 0), reverse=True)
        }
        normalized["map_popularity"] = active_map_counts

    return normalized


def model_info_payload():
    state = normalize_training_state(read_json(TRAINING_STATE_PATH))
    try:
        from evaluation.shadow_ledger import model_version_payload

        model_versions = model_version_payload()
    except Exception as exc:
        model_versions = {"versions": [], "evaluations": [], "error": str(exc)}
    checkpoints = {
        "model_checkpoint": file_meta(PROJECT_ROOT / "data" / "checkpoints" / "best_mvp_model.pt"),
        "scaler": file_meta(PROJECT_ROOT / "data" / "checkpoints" / "scaler.pkl"),
        "features": file_meta(PROJECT_ROOT / "data" / "processed" / "features.parquet"),
        "clean_maps": file_meta(PROJECT_ROOT / "data" / "processed" / "clean_maps.parquet"),
    }
    return {
        "training_state": state,
        "training_state_file": file_meta(TRAINING_STATE_PATH),
        "checkpoints": checkpoints,
        "model_versions": model_versions,
    }


def file_meta(path):
    if not path.exists():
        return {"exists": False, "path": str(path.relative_to(PROJECT_ROOT))}
    stat = path.stat()
    return {
        "exists": True,
        "path": str(path.relative_to(PROJECT_ROOT)),
        "bytes": stat.st_size,
        "modified": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
    }


def latest_prediction_report():
    candidates = sorted(
        REPORTS_DIR.glob("predictions_report*.html"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return candidates[0] if candidates else None


def existing_performance_report():
    return PERFORMANCE_REPORT_PATH if PERFORMANCE_REPORT_PATH.exists() else None


def generate_performance_report():
    REPORTS_DIR.mkdir(exist_ok=True)
    try:
        from evaluation.shadow_ledger import show_report

        show_report(str(PERFORMANCE_REPORT_PATH), open_browser=False)
        return PERFORMANCE_REPORT_PATH
    except Exception as exc:
        fallback = REPORTS_DIR / "dashboard_performance_error.html"
        fallback.write_text(
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<title>Performance Report Unavailable</title>"
            "<style>body{font-family:system-ui;background:#0d1117;color:#eef4f8;padding:28px}"
            "pre{white-space:pre-wrap;background:#151b23;border:1px solid #2d3744;border-radius:8px;padding:14px}</style>"
            "</head><body><h1>Performance report unavailable</h1>"
            "<p>The shadow ledger report could not be generated.</p>"
            f"<pre>{escape_html(str(exc))}</pre></body></html>",
            encoding="utf-8",
        )
        return fallback


def file_signature(*paths):
    signature = []
    for path in paths:
        if path.exists():
            signature.append((str(path), path.stat().st_mtime_ns, path.stat().st_size))
        else:
            signature.append((str(path), None, None))
    return tuple(signature)


def get_playground_predictor_context():
    from model.predict import PredictorContext

    signature = file_signature(CLEAN_MAPS_PATH, MODEL_CHECKPOINT_PATH, SCALER_PATH)
    with playground_lock:
        if playground_predictor_cache["ctx"] is None or playground_predictor_cache["signature"] != signature:
            playground_predictor_cache["ctx"] = PredictorContext()
            playground_predictor_cache["signature"] = signature
        return playground_predictor_cache["ctx"]


def get_playground_forfeit_context():
    from model.forfeit import ForfeitPredictorContext

    signature = file_signature(FORFEIT_MODEL_PATH)
    with playground_lock:
        if playground_forfeit_cache["ctx"] is None or playground_forfeit_cache["signature"] != signature:
            playground_forfeit_cache["ctx"] = ForfeitPredictorContext()
            playground_forfeit_cache["signature"] = signature
        return playground_forfeit_cache["ctx"]


def playground_options_payload():
    from config import DEFAULT_TEAM_RANK, MC_ITERATIONS, MC_THRESHOLD, SWISS_STAGE_ITERATIONS, SWISS_VETO_ITERATIONS
    from model.veto_sim import MAP_POOL

    teams = []
    maps = list(MAP_POOL)
    if CLEAN_MAPS_PATH.exists():
        import pandas as pd

        df = pd.read_parquet(CLEAN_MAPS_PATH)
        maps = sorted(set(maps).union(str(name) for name in df.get("map_name", []) if str(name) in set(MAP_POOL)))
        team_rows = []
        for side in ("a", "b"):
            id_col = f"team_{side}_id"
            name_col = f"team_{side}_name"
            rank_col = f"team_{side}_world_rank"
            if id_col not in df.columns:
                continue
            columns = ["date", id_col]
            if name_col in df.columns:
                columns.append(name_col)
            if rank_col in df.columns:
                columns.append(rank_col)
            subset = df[columns].copy()
            subset = subset.rename(columns={id_col: "id", name_col: "name", rank_col: "rank"})
            if "name" not in subset.columns:
                subset["name"] = subset["id"]
            if "rank" not in subset.columns:
                subset["rank"] = DEFAULT_TEAM_RANK
            team_rows.append(subset[["date", "id", "name", "rank"]])

        if team_rows:
            team_df = pd.concat(team_rows, ignore_index=True)
            team_df = team_df.dropna(subset=["id"]).sort_values("date")
            latest = team_df.groupby("id", as_index=False).tail(1)
            teams = [
                {
                    "id": str(row["id"]),
                    "name": str(row["name"] or row["id"]),
                    "rank": int(row["rank"]) if pd.notna(row["rank"]) else DEFAULT_TEAM_RANK,
                }
                for _, row in latest.iterrows()
            ]
            teams.sort(key=lambda item: (item["rank"] if item["rank"] != DEFAULT_TEAM_RANK else 9999, item["name"]))

    return {
        "teams": teams,
        "maps": maps,
        "defaults": {
            "iterations": MC_ITERATIONS,
            "threshold": MC_THRESHOLD,
            "swiss_veto_iterations": SWISS_VETO_ITERATIONS,
            "swiss_iterations": SWISS_STAGE_ITERATIONS,
        },
    }


def normalize_map_names(raw_maps):
    from model.veto_sim import MAP_POOL
    from processing.map_pool import canonical_map_name

    if isinstance(raw_maps, str):
        candidates = [part.strip() for part in re.split(r"[\n,]+", raw_maps) if part.strip()]
    elif isinstance(raw_maps, list):
        candidates = [str(part).strip() for part in raw_maps if str(part).strip()]
    else:
        candidates = []

    maps = []
    unknown = []
    for candidate in candidates:
        canonical = canonical_map_name(candidate)
        if canonical in MAP_POOL:
            maps.append(canonical)
        else:
            unknown.append(candidate)
    return maps, unknown


def parse_positive_int(value, default, minimum=1, maximum=50000):
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(minimum, min(maximum, parsed))


def parse_probability(value, default, minimum=0.1, maximum=1.0):
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return default
    if parsed > 1:
        parsed = parsed / 100
    return max(minimum, min(maximum, parsed))


def parse_team_choice(value, team_a_id, team_b_id):
    from model.predict import normalize_name

    normalized = normalize_name(value or "")
    if normalized in {"", "RANDOM", "AUTO"}:
        return None
    if normalized in {"A", "TEAM_A"} or normalized == team_a_id:
        return "a"
    if normalized in {"B", "TEAM_B"} or normalized == team_b_id:
        return "b"
    return None


def raw_recent_record(history, current_date, days=None):
    if not history:
        return {"matches": 0, "wins": 0, "win_rate": None}
    cutoff = current_date - __import__("pandas").Timedelta(days=days) if days else None
    outcomes = []
    for item in history:
        if cutoff is not None and item[0] < cutoff:
            continue
        if len(item) >= 3:
            outcomes.append(1 if item[1] > item[2] else 0)
        else:
            outcomes.append(int(item[1]))
    wins = int(sum(outcomes))
    matches = len(outcomes)
    return {"matches": matches, "wins": wins, "win_rate": (wins / matches if matches else None)}


def lan_rate(history, current_date, days):
    if not history:
        return None
    import pandas as pd

    cutoff = current_date - pd.Timedelta(days=days)
    recent = [int(value) for date, value in history if date >= cutoff]
    if not recent:
        return None
    return sum(recent) / len(recent)


def pick_comfort(ctx, team_id, map_name, current_date, days=30):
    import pandas as pd

    cutoff = current_date - pd.Timedelta(days=days)
    picks = len([date for date in ctx.team_fpicks.get(team_id, {}).get(map_name, []) if date >= cutoff])
    total = len([date for date in ctx.team_tseries.get(team_id, []) if date >= cutoff])
    return {"picks": picks, "series": total, "rate": picks / total if total else None}


def natural_team_profile(ctx, team_id, team_label, veto_stats, opponent_id=None):
    import math
    import pandas as pd

    from config import DEFAULT_TEAM_RANK, FORM_WINDOW_DAYS, FORM_WINDOW_DAYS_LONG, MAP_WINDOW_DAYS
    from model.veto_sim import MAP_POOL
    from processing.features import get_sos

    now = pd.to_datetime(datetime.now(timezone.utc))
    rank = ctx.latest_ranks.get(team_id, {}).get("world", DEFAULT_TEAM_RANK)
    histories = ctx.gen_histories.get(team_id, [])
    recent_90 = raw_recent_record(histories, now, FORM_WINDOW_DAYS_LONG)
    recent_30 = raw_recent_record(histories, now, FORM_WINDOW_DAYS)
    recent_all = raw_recent_record(histories, now, None)
    avg_opp_rank_90 = math.exp(get_sos(ctx.sos_histories.get(team_id, []), now, FORM_WINDOW_DAYS_LONG))

    maps = []
    for map_name in MAP_POOL:
        record = raw_recent_record(ctx.map_histories.get(team_id, {}).get(map_name, []), now, MAP_WINDOW_DAYS)
        comfort = pick_comfort(ctx, team_id, map_name, now, FORM_WINDOW_DAYS)
        veto_map = veto_stats.get(map_name, {})
        maps.append(
            {
                "map": map_name,
                "wins": record["wins"],
                "matches": record["matches"],
                "win_rate": record["win_rate"],
                "picks": int(veto_map.get("picks", 0)),
                "pick_rate": comfort["rate"],
                "pick_series": comfort["series"],
            }
        )

    h2h = {}
    if opponent_id:
        h2h_key = tuple(sorted([str(team_id), str(opponent_id)]))
        all_h2h = ctx.h2h_history.get(h2h_key, [])
        for days in (30, 90):
            cutoff = now - pd.Timedelta(days=days)
            recent = [winner for date, winner in all_h2h if date >= cutoff]
            h2h[f"{days}d"] = {
                "wins": sum(1 for winner in recent if winner == str(team_id)),
                "maps": len(recent),
            }
        h2h["all"] = {
            "wins": sum(1 for _, winner in all_h2h if winner == str(team_id)),
            "maps": len(all_h2h),
        }

    return {
        "id": team_id,
        "name": team_label,
        "world_rank": None if rank == DEFAULT_TEAM_RANK else int(rank),
        "rank_fallback": rank == DEFAULT_TEAM_RANK,
        "maps_in_database": len(histories),
        "recent": {"90d": recent_90, "30d": recent_30, "all": recent_all},
        "win_streak": int(ctx.latest_streaks.get(team_id, 0)),
        "lan_rate_30d": lan_rate(ctx.lan_histories.get(team_id, []), now, FORM_WINDOW_DAYS),
        "average_opponent_rank_90d": round(avg_opp_rank_90, 1),
        "veto_series_90d": int(veto_stats.get("metadata", {}).get("total_series", 0)),
        "map_stats": maps,
        "head_to_head": h2h,
    }


def veto_steps_for_format(series_format):
    if series_format == "bo1":
        return [
            ("ban", "a", True), ("ban", "a", True),
            ("ban", "b", True), ("ban", "b", True), ("ban", "b", True),
            ("ban", "a", False),
        ]
    if series_format == "bo5":
        return [
            ("ban", "a", True), ("ban", "b", True),
            ("pick", "a"), ("pick", "b"),
            ("pick", "a"), ("pick", "b"),
        ]
    return [
        ("ban", "a", True), ("ban", "b", True),
        ("pick", "a"), ("pick", "b"),
        ("ban", "a", False), ("ban", "b", False),
    ]


def simulate_veto_actions(stats_a, stats_b, team_a_name, team_b_name, series_format, iters, starts_veto):
    from model import veto_sim

    sequence_counts = {}
    map_counts = {map_name: 0 for map_name in veto_sim.MAP_POOL}

    for _ in range(iters):
        starter = starts_veto if starts_veto in {"a", "b"} else ("a" if random.random() < 0.5 else "b")
        if starter == "a":
            side_stats = {"a": stats_a, "b": stats_b}
            side_names = {"a": team_a_name, "b": team_b_name}
        else:
            side_stats = {"a": stats_b, "b": stats_a}
            side_names = {"a": team_b_name, "b": team_a_name}

        pool = veto_sim.MAP_POOL.copy()
        actions = []
        played_maps = []
        for step in veto_steps_for_format(series_format):
            move_type = step[0]
            side = step[1]
            current = side_stats[side]
            opponent = side_stats["b" if side == "a" else "a"]
            if move_type == "ban":
                weights = veto_sim.get_ban_weight(current, opponent, pool, is_first_ban=step[2])
                map_name = random.choices(pool, weights=weights, k=1)[0]
                pool.remove(map_name)
                actions.append({"team": side_names[side], "action": "bans", "map": map_name})
            else:
                weights = veto_sim.get_pick_weight(current, pool)
                map_name = random.choices(pool, weights=weights, k=1)[0]
                pool.remove(map_name)
                played_maps.append(map_name)
                actions.append({"team": side_names[side], "action": "picks", "map": map_name})

        decider = pool[0]
        played_maps.append(decider)
        actions.append({"team": "Decider", "action": "left", "map": decider})
        for map_name in played_maps:
            map_counts[map_name] += 1

        key = " | ".join(f"{action['team']} {action['action']} {action['map']}" for action in actions)
        if key not in sequence_counts:
            sequence_counts[key] = {"count": 0, "actions": actions, "maps": played_maps}
        sequence_counts[key]["count"] += 1

    top_vetoes = sorted(sequence_counts.values(), key=lambda item: item["count"], reverse=True)[:8]
    return {
        "top_vetoes": [
            {
                "probability": item["count"] / iters if iters else 0,
                "count": item["count"],
                "actions": item["actions"],
                "maps": item["maps"],
            }
            for item in top_vetoes
        ],
        "map_appearance": [
            {"map": map_name, "probability": count / iters if iters else 0, "count": count}
            for map_name, count in sorted(map_counts.items(), key=lambda pair: pair[1], reverse=True)
        ],
    }


def top_map_sequences(sequence_counts, iters, limit=8):
    return [
        {"maps": seq.split(","), "probability": count / iters if iters else 0, "count": count}
        for seq, count in sorted(sequence_counts.items(), key=lambda pair: pair[1], reverse=True)[:limit]
    ]


def bracket_match_payload(round_name, label, left_dist, right_dist, match_format, probability_lookup):
    outcomes = {}
    matchup_rows = []
    for left_team, left_probability in left_dist.items():
        if left_probability <= 0:
            continue
        for right_team, right_probability in right_dist.items():
            if right_probability <= 0:
                continue
            matchup_probability = left_probability * right_probability
            left_win_probability = probability_lookup(left_team, right_team, match_format)
            outcomes[left_team] = outcomes.get(left_team, 0) + matchup_probability * left_win_probability
            outcomes[right_team] = outcomes.get(right_team, 0) + matchup_probability * (1 - left_win_probability)
            matchup_rows.append(
                {
                    "team_a": left_team,
                    "team_b": right_team,
                    "probability": matchup_probability,
                    "team_a_win_probability": left_win_probability,
                }
            )

    return {
        "round": round_name,
        "label": label,
        "format": match_format,
        "left": sorted(left_dist),
        "right": sorted(right_dist),
        "outcomes": outcomes,
        "matchups": sorted(matchup_rows, key=lambda item: item["probability"], reverse=True),
    }


class SwissTeam:
    def __init__(self, name, initial_seed):
        self.name = name
        self.initial_seed = initial_seed
        self.wins = 0
        self.losses = 0
        self.buchholz = 0
        self.opponents = []  # history of opponent names (strings)


# Valve Counter-Strike Major Supplemental Rulebook: 15-row priority table for
# 6-team Swiss pools (Rounds 4 and 5: 2-1, 1-2, 2-2), using 0-based indices
# into the pool sorted by (-buchholz, initial_seed).
VALVE_SIX_TEAM_SWISS_PRIORITIES = (
    ((0, 5), (1, 4), (2, 3)),  # 1: 1v6, 2v5, 3v4
    ((0, 5), (1, 3), (2, 4)),  # 2: 1v6, 2v4, 3v5
    ((0, 4), (1, 5), (2, 3)),  # 3: 1v5, 2v6, 3v4
    ((0, 4), (1, 3), (2, 5)),  # 4: 1v5, 2v4, 3v6
    ((0, 3), (1, 5), (2, 4)),  # 5: 1v4, 2v6, 3v5
    ((0, 3), (1, 4), (2, 5)),  # 6: 1v4, 2v5, 3v6
    ((0, 5), (1, 2), (3, 4)),  # 7: 1v6, 2v3, 4v5
    ((0, 4), (1, 2), (3, 5)),  # 8: 1v5, 2v3, 4v6
    ((0, 2), (1, 5), (3, 4)),  # 9: 1v3, 2v6, 4v5
    ((0, 2), (1, 4), (3, 5)),  # 10: 1v3, 2v5, 4v6
    ((0, 3), (1, 2), (4, 5)),  # 11: 1v4, 2v3, 5v6
    ((0, 2), (1, 3), (4, 5)),  # 12: 1v3, 2v4, 5v6
    ((0, 1), (2, 5), (3, 4)),  # 13: 1v2, 3v6, 4v5
    ((0, 1), (2, 4), (3, 5)),  # 14: 1v2, 3v5, 4v6
    ((0, 1), (2, 3), (4, 5)),  # 15: 1v2, 3v4, 5v6
)


def find_swiss_pairings(unpaired_teams, history):
    if not unpaired_teams:
        return []
    if len(unpaired_teams) == 6:
        for priority_row in VALVE_SIX_TEAM_SWISS_PRIORITIES:
            candidate = [(unpaired_teams[i], unpaired_teams[j]) for i, j in priority_row]
            if all(team_b.name not in history[team_a.name] for team_a, team_b in candidate):
                return candidate
        return None
    team_a = unpaired_teams[0]
    for i in range(len(unpaired_teams) - 1, 0, -1):
        team_b = unpaired_teams[i]
        if team_b.name not in history[team_a.name]:
            remaining = [t for t in unpaired_teams if t != team_a and t != team_b]
            sub_pairings = find_swiss_pairings(remaining, history)
            if sub_pairings is not None:
                return [(team_a, team_b)] + sub_pairings
    return None


def optimize_pickem(teams, run_records, iters, top_k=10):
    import heapq
    import itertools

    total_runs = len(run_records)
    if total_runs == 0 or len(teams) != 16 or top_k <= 0:
        return {
            "success_probability": 0.0,
            "expected_correct": 0.0,
            "picks_3_0": [],
            "picks_0_3": [],
            "picks_qual": [],
            "top_combinations": [],
        }

    team_to_idx = {name: i for i, name in enumerate(teams)}

    # Precompute bitmasks across all simulated runs
    team_3_0_mask = [0] * 16
    team_0_3_mask = [0] * 16
    team_qual_mask = [0] * 16

    for i, run_record in enumerate(run_records):
        bit = 1 << i
        for team_name, record in run_record.items():
            t_idx = team_to_idx[team_name]
            if record == "3-0":
                team_3_0_mask[t_idx] |= bit
            elif record == "0-3":
                team_0_3_mask[t_idx] |= bit
            elif record in ("3-1", "3-2"):
                team_qual_mask[t_idx] |= bit

    c30 = [m.bit_count() for m in team_3_0_mask]
    c03 = [m.bit_count() for m in team_0_3_mask]
    cq = [m.bit_count() for m in team_qual_mask]
    all_mask = (1 << total_runs) - 1

    # Precompute and order 3-0 and 0-3 pairs by individual hit totals descending
    # so strong combinations populate the top-k heap immediately and tighten pruning.
    pairs_30 = []
    for a, b in itertools.combinations(range(16), 2):
        ma, mb = team_3_0_mask[a], team_3_0_mask[b]
        u_any = ma | mb
        u2 = ma & mb
        u1 = u_any ^ u2
        u0 = all_mask ^ u_any
        pairs_30.append((c30[a] + c30[b], a, b, u0, u1, u2))
    pairs_30.sort(key=lambda item: (-item[0], item[1], item[2]))

    pairs_03 = []
    for c, d in itertools.combinations(range(16), 2):
        mc, md = team_0_3_mask[c], team_0_3_mask[d]
        v_any = mc | md
        v2 = mc & md
        v1 = v_any ^ v2
        v0 = all_mask ^ v_any
        pairs_03.append((c03[c] + c03[d], c, d, v0, v1, v2))
    pairs_03.sort(key=lambda item: (-item[0], item[1], item[2]))

    qual_order = sorted(range(16), key=lambda t: (-cq[t], t))

    # Min-heap of exact top_k combinations:
    # (successes, expected_hits_sum, neg_p30, neg_p03, neg_pqual, p30, p03, pqual)
    top_heap = []
    min_succ = -1

    # Exact branch-and-bound over all 10,090,080 valid combinations
    for c30_sum, a, b, u0, u1, u2 in pairs_30:
        for c03_sum, c, d, v0, v1, v2 in pairs_03:
            if c == a or c == b or d == a or d == b:
                continue

            base_exp = c30_sum + c03_sum
            eq4_0 = u2 & v2
            eq3_0 = (u2 & v1) | (u1 & v2)
            eq2_0 = (u2 & v0) | (u1 & v1) | (u0 & v2)
            eq1_0 = (u1 & v0) | (u0 & v1)
            eq0_0 = u0 & v0

            rem = [t for t in qual_order if t != a and t != b and t != c and t != d]
            rmq = [team_qual_mask[t] for t in rem]
            rcq = [cq[t] for t in rem]

            # Suffix >=k hit masks for exact upper-bound pruning
            s1 = [0] * 13
            s2 = [0] * 13
            s3 = [0] * 13
            s4 = [0] * 13
            s5 = [0] * 13
            g1 = g2 = g3 = g4 = g5 = 0
            for idx in range(11, -1, -1):
                m = rmq[idx]
                g5 |= g4 & m
                g4 |= g3 & m
                g3 |= g2 & m
                g2 |= g1 & m
                g1 |= m
                s1[idx] = g1
                s2[idx] = g2
                s3[idx] = g3
                s4[idx] = g4
                s5[idx] = g5

            if min_succ >= 0:
                ub0 = (
                    (eq4_0 & s1[0])
                    | (eq3_0 & s2[0])
                    | (eq2_0 & s3[0])
                    | (eq1_0 & s4[0])
                    | (eq0_0 & s5[0])
                ).bit_count()
                if ub0 < min_succ:
                    continue

            p30 = (a, b) if a < b else (b, a)
            p03 = (c, d) if c < d else (d, c)
            neg_p30 = (-p30[0], -p30[1])
            neg_p03 = (-p03[0], -p03[1])

            for i0 in range(7):
                m0 = rmq[i0]
                e0 = base_exp + rcq[i0]
                ge5_1 = eq4_0 & m0
                t3 = eq3_0 & m0
                eq4_1 = (eq4_0 ^ ge5_1) | t3
                t2 = eq2_0 & m0
                eq3_1 = (eq3_0 ^ t3) | t2
                t1 = eq1_0 & m0
                eq2_1 = (eq2_0 ^ t2) | t1
                t0 = eq0_0 & m0
                eq1_1 = (eq1_0 ^ t1) | t0
                eq0_1 = eq0_0 ^ t0

                nxt0 = i0 + 1
                if min_succ >= 0:
                    ub1 = (
                        ge5_1
                        | (eq4_1 & s1[nxt0])
                        | (eq3_1 & s2[nxt0])
                        | (eq2_1 & s3[nxt0])
                        | (eq1_1 & s4[nxt0])
                        | (eq0_1 & s5[nxt0])
                    ).bit_count()
                    if ub1 < min_succ:
                        continue

                for i1 in range(nxt0, 8):
                    m1 = rmq[i1]
                    e1 = e0 + rcq[i1]
                    t4 = eq4_1 & m1
                    ge5_2 = ge5_1 | t4
                    t3 = eq3_1 & m1
                    eq4_2 = (eq4_1 ^ t4) | t3
                    t2 = eq2_1 & m1
                    eq3_2 = (eq3_1 ^ t3) | t2
                    t1 = eq1_1 & m1
                    eq2_2 = (eq2_1 ^ t2) | t1
                    eq1_2 = (eq1_1 ^ t1) | (eq0_1 & m1)

                    nxt1 = i1 + 1
                    if min_succ >= 0:
                        ub2 = (
                            ge5_2
                            | (eq4_2 & s1[nxt1])
                            | (eq3_2 & s2[nxt1])
                            | (eq2_2 & s3[nxt1])
                            | (eq1_2 & s4[nxt1])
                        ).bit_count()
                        if ub2 < min_succ:
                            continue

                    for i2 in range(nxt1, 9):
                        m2 = rmq[i2]
                        e2 = e1 + rcq[i2]
                        t4 = eq4_2 & m2
                        ge5_3 = ge5_2 | t4
                        t3 = eq3_2 & m2
                        eq4_3 = (eq4_2 ^ t4) | t3
                        t2 = eq2_2 & m2
                        eq3_3 = (eq3_2 ^ t3) | t2
                        eq2_3 = (eq2_2 ^ t2) | (eq1_2 & m2)

                        nxt2 = i2 + 1
                        if min_succ >= 0:
                            ub3 = (
                                ge5_3
                                | (eq4_3 & s1[nxt2])
                                | (eq3_3 & s2[nxt2])
                                | (eq2_3 & s3[nxt2])
                            ).bit_count()
                            if ub3 < min_succ:
                                continue

                        for i3 in range(nxt2, 10):
                            m3 = rmq[i3]
                            e3 = e2 + rcq[i3]
                            t4 = eq4_3 & m3
                            ge5_4 = ge5_3 | t4
                            t3 = eq3_3 & m3
                            eq4_4 = (eq4_3 ^ t4) | t3
                            eq3_4 = (eq3_3 ^ t3) | (eq2_3 & m3)

                            nxt3 = i3 + 1
                            if min_succ >= 0:
                                ub4 = (
                                    ge5_4
                                    | (eq4_4 & s1[nxt3])
                                    | (eq3_4 & s2[nxt3])
                                ).bit_count()
                                if ub4 < min_succ:
                                    continue

                            for i4 in range(nxt3, 11):
                                m4 = rmq[i4]
                                e4 = e3 + rcq[i4]
                                t4 = eq4_4 & m4
                                ge5_5 = ge5_4 | t4
                                eq4_5 = (eq4_4 ^ t4) | (eq3_4 & m4)

                                ge5_cnt = ge5_5.bit_count()
                                nxt4 = i4 + 1
                                if min_succ >= 0:
                                    if ge5_cnt + (eq4_5 & s1[nxt4]).bit_count() < min_succ:
                                        continue

                                for i5 in range(nxt4, 12):
                                    succ = ge5_cnt + (eq4_5 & rmq[i5]).bit_count()
                                    if succ >= min_succ:
                                        exp_sum = e4 + rcq[i5]
                                        pqual = tuple(sorted((rem[i0], rem[i1], rem[i2], rem[i3], rem[i4], rem[i5])))
                                        neg_pqual = tuple(-t for t in pqual)
                                        entry = (succ, exp_sum, neg_p30, neg_p03, neg_pqual, p30, p03, pqual)
                                        if len(top_heap) < top_k:
                                            heapq.heappush(top_heap, entry)
                                            if len(top_heap) == top_k:
                                                min_succ = top_heap[0][0]
                                        elif entry[:5] > top_heap[0][:5]:
                                            heapq.heapreplace(top_heap, entry)
                                            min_succ = top_heap[0][0]

    ranked = sorted(top_heap, key=lambda x: (-x[0], -x[1], x[5], x[6], x[7]))
    top_combinations = []
    for rank_idx, (succ, exp_sum, _np30, _np03, _npq, p30, p03, pqual) in enumerate(ranked, start=1):
        top_combinations.append({
            "rank": rank_idx,
            "success_probability": float(succ / total_runs),
            "expected_correct": float(exp_sum / total_runs),
            "picks_3_0": [teams[t] for t in sorted(p30, key=lambda t: (-c30[t], t))],
            "picks_0_3": [teams[t] for t in sorted(p03, key=lambda t: (-c03[t], t))],
            "picks_qual": [teams[t] for t in sorted(pqual, key=lambda t: (-cq[t], t))],
        })

    best = top_combinations[0]
    return {
        "success_probability": best["success_probability"],
        "expected_correct": best["expected_correct"],
        "picks_3_0": best["picks_3_0"],
        "picks_0_3": best["picks_0_3"],
        "picks_qual": best["picks_qual"],
        "top_combinations": top_combinations,
    }


def optimize_playoff_pickem(teams, series_format, grand_final_format, probability_lookup, top_k=10):
    if len(teams) != 8 or top_k <= 0:
        return None

    qf_matchups = (
        (teams[0], teams[1]),
        (teams[2], teams[3]),
        (teams[4], teams[5]),
        (teams[6], teams[7]),
    )
    qf_probs = [probability_lookup(left, right, series_format) for left, right in qf_matchups]

    outcomes = []
    for mask in range(128):
        p = 1.0
        qf_winners = []
        for idx, (left, right) in enumerate(qf_matchups):
            bit = (mask >> idx) & 1
            prob_left = qf_probs[idx]
            if bit == 0:
                qf_winners.append(left)
                p *= prob_left
            else:
                qf_winners.append(right)
                p *= 1.0 - prob_left

        sf1_prob = probability_lookup(qf_winners[0], qf_winners[1], series_format)
        if ((mask >> 4) & 1) == 0:
            sf1_winner = qf_winners[0]
            p *= sf1_prob
        else:
            sf1_winner = qf_winners[1]
            p *= 1.0 - sf1_prob

        sf2_prob = probability_lookup(qf_winners[2], qf_winners[3], series_format)
        if ((mask >> 5) & 1) == 0:
            sf2_winner = qf_winners[2]
            p *= sf2_prob
        else:
            sf2_winner = qf_winners[3]
            p *= 1.0 - sf2_prob

        gf_prob = probability_lookup(sf1_winner, sf2_winner, grand_final_format)
        if ((mask >> 6) & 1) == 0:
            gf_winner = sf1_winner
            p *= gf_prob
        else:
            gf_winner = sf2_winner
            p *= 1.0 - gf_prob

        outcomes.append(
            (
                p,
                qf_winners[0],
                qf_winners[1],
                qf_winners[2],
                qf_winners[3],
                sf1_winner,
                sf2_winner,
                gf_winner,
            )
        )

    evaluated = []
    for cand_mask in range(128):
        p_qf = [
            qf_matchups[idx][0] if ((cand_mask >> idx) & 1) == 0 else qf_matchups[idx][1]
            for idx in range(4)
        ]
        p_sf1 = p_qf[0] if ((cand_mask >> 4) & 1) == 0 else p_qf[1]
        p_sf2 = p_qf[2] if ((cand_mask >> 5) & 1) == 0 else p_qf[3]
        p_gf = p_sf1 if ((cand_mask >> 6) & 1) == 0 else p_sf2

        expected_challenges = 0.0
        diamond_prob = 0.0
        qf_challenge_prob = 0.0
        sf_challenge_prob = 0.0
        gf_challenge_prob = 0.0
        expected_correct = 0.0
        challenge_dist = {"0": 0.0, "1": 0.0, "2": 0.0, "3": 0.0}

        for prob, w_qf1, w_qf2, w_qf3, w_qf4, w_sf1, w_sf2, w_gf in outcomes:
            qf_hits = (
                (p_qf[0] == w_qf1)
                + (p_qf[1] == w_qf2)
                + (p_qf[2] == w_qf3)
                + (p_qf[3] == w_qf4)
            )
            sf_hits = (p_sf1 == w_sf1) + (p_sf2 == w_sf2)
            gf_hit = 1 if p_gf == w_gf else 0

            pass_qf = qf_hits >= 2
            pass_sf = sf_hits >= 1
            pass_gf = gf_hit == 1
            challenges_passed = int(pass_qf) + int(pass_sf) + int(pass_gf)

            expected_challenges += prob * challenges_passed
            if pass_qf and pass_sf and pass_gf:
                diamond_prob += prob
            if pass_qf:
                qf_challenge_prob += prob
            if pass_sf:
                sf_challenge_prob += prob
            if pass_gf:
                gf_challenge_prob += prob
            expected_correct += prob * (qf_hits + sf_hits + gf_hit)
            challenge_dist[str(challenges_passed)] += prob

        evaluated.append(
            {
                "expected_challenges": float(expected_challenges),
                "diamond_probability": float(diamond_prob),
                "qf_challenge_probability": float(qf_challenge_prob),
                "sf_challenge_probability": float(sf_challenge_prob),
                "gf_challenge_probability": float(gf_challenge_prob),
                "expected_correct": float(expected_correct),
                "challenge_distribution": {k: float(v) for k, v in challenge_dist.items()},
                "qf_picks": tuple(p_qf),
                "sf_picks": (p_sf1, p_sf2),
                "gf_pick": p_gf,
            }
        )

    def format_ranked(items):
        return [
            {
                "rank": rank_idx,
                "expected_challenges": item["expected_challenges"],
                "diamond_probability": item["diamond_probability"],
                "qf_challenge_probability": item["qf_challenge_probability"],
                "sf_challenge_probability": item["sf_challenge_probability"],
                "gf_challenge_probability": item["gf_challenge_probability"],
                "expected_correct": item["expected_correct"],
                "challenge_distribution": dict(item["challenge_distribution"]),
                "picks": {
                    "quarterfinals": list(item["qf_picks"]),
                    "semifinals": list(item["sf_picks"]),
                    "grand_final": item["gf_pick"],
                },
            }
            for rank_idx, item in enumerate(items[:top_k], start=1)
        ]

    by_expected = sorted(
        evaluated,
        key=lambda x: (
            -round(x["expected_challenges"], 12),
            -round(x["diamond_probability"], 12),
            -round(x["expected_correct"], 12),
            x["qf_picks"],
            x["sf_picks"],
            x["gf_pick"],
        ),
    )
    by_diamond = sorted(
        evaluated,
        key=lambda x: (
            -round(x["diamond_probability"], 12),
            -round(x["expected_challenges"], 12),
            -round(x["expected_correct"], 12),
            x["qf_picks"],
            x["sf_picks"],
            x["gf_pick"],
        ),
    )

    top_expected = format_ranked(by_expected)
    top_diamond = format_ranked(by_diamond)
    best = top_expected[0]

    return {
        "type": "playoff",
        "default_mode": "expected_challenges",
        "total_brackets_evaluated": 128,
        "modes": {
            "expected_challenges": {
                "label": "Maximize Challenges",
                "top_combinations": top_expected,
            },
            "diamond": {
                "label": "Maximize Diamond",
                "top_combinations": top_diamond,
            },
        },
        "expected_challenges": best["expected_challenges"],
        "diamond_probability": best["diamond_probability"],
        "qf_challenge_probability": best["qf_challenge_probability"],
        "sf_challenge_probability": best["sf_challenge_probability"],
        "gf_challenge_probability": best["gf_challenge_probability"],
        "expected_correct": best["expected_correct"],
        "picks": best["picks"],
    }


def simulate_swiss_stage(teams, series_format, threshold, iters, probability_lookup, bo3_only=False):
    import random
    
    qualifications = {team: 0 for team in teams}
    record_counts = {team: {
        "3-0": 0, "3-1": 0, "3-2": 0,
        "2-3": 0, "1-3": 0, "0-3": 0
    } for team in teams}
    
    run_records = []
    
    slot_matchups = {}  # (round, record_key, slot_idx) -> { (team_a, team_b): count }
    slot_winners = {}   # (round, record_key, slot_idx) -> { (team_a, team_b): count_t_a_won }
    
    for _ in range(iters):
        team_objs = [SwissTeam(name, idx) for idx, name in enumerate(teams)]
        team_map = {t.name: t for t in team_objs}
        
        for r in range(1, 6):
            active = [t for t in team_objs if t.wins < 3 and t.losses < 3]
            if not active:
                break
                
            # Update Buchholz scores (wins - losses of faced opponents)
            for t in active:
                t.buchholz = sum((team_map[opp_name].wins - team_map[opp_name].losses) for opp_name in t.opponents)
                
            # Group by current record
            pools = {}
            for t in active:
                key = f"{t.wins}-{t.losses}"
                pools.setdefault(key, []).append(t)
                
            for record_key, pool_teams in pools.items():
                # Sort pool: primary Buchholz descending, secondary Initial Seed ascending
                pool_teams.sort(key=lambda t: (-t.buchholz, t.initial_seed))
                
                if r == 1:
                    # Round 1 in Swiss Major stages pairs teams using 1 vs 9, 2 vs 10, etc. (i vs i + 8)
                    pairings = []
                    n = len(pool_teams)
                    for i in range(n // 2):
                        pairings.append((pool_teams[i], pool_teams[i + n // 2]))
                else:
                    # Pair subsequent rounds using the recursive backtracking algorithm
                    pairings = find_swiss_pairings(pool_teams, {t.name: set(t.opponents) for t in pool_teams})
                    if pairings is None:
                        # Fallback: simple folded pairing to prevent deadlock
                        pairings = []
                        n = len(pool_teams)
                        for i in range(n // 2):
                            pairings.append((pool_teams[i], pool_teams[n - 1 - i]))
                        
                for slot_idx, (t_a, t_b) in enumerate(pairings):
                    # Valve Major Swiss rules: advancement/elimination matches (wins=2 or losses=2) are BO3, others BO1
                    if bo3_only:
                        m_fmt = "bo3"
                    else:
                        m_fmt = "bo3" if (t_a.wins == 2 or t_a.losses == 2) else "bo1"
                        
                    prob_a = probability_lookup(t_a.name, t_b.name, m_fmt)
                    
                    if random.random() < prob_a:
                        winner, loser = t_a, t_b
                        is_a_winner = True
                    else:
                        winner, loser = t_b, t_a
                        is_a_winner = False
                        
                    winner.wins += 1
                    loser.losses += 1
                    t_a.opponents.append(t_b.name)
                    t_b.opponents.append(t_a.name)
                    
                    stat_key = (r, record_key, slot_idx)
                    matchup_pair = (t_a.name, t_b.name)
                    
                    slot_matchups.setdefault(stat_key, {})
                    slot_matchups[stat_key][matchup_pair] = slot_matchups[stat_key].get(matchup_pair, 0) + 1
                    
                    slot_winners.setdefault(stat_key, {})
                    if is_a_winner:
                        slot_winners[stat_key][matchup_pair] = slot_winners[stat_key].get(matchup_pair, 0) + 1
                        
        run_record = {}
        for t in team_objs:
            if t.wins == 3:
                qualifications[t.name] += 1
                record_counts[t.name][f"3-{t.losses}"] += 1
                run_record[t.name] = f"3-{t.losses}"
            elif t.losses == 3:
                record_counts[t.name][f"{t.wins}-3"] += 1
                run_record[t.name] = f"{t.wins}-3"
        run_records.append(run_record)
                
    # Build rounds structure
    rounds = []
    for r in range(1, 6):
        round_matches = []
        if r == 1:
            pool_keys = ["0-0"]
        elif r == 2:
            pool_keys = ["1-0", "0-1"]
        elif r == 3:
            pool_keys = ["2-0", "1-1", "0-2"]
        elif r == 4:
            pool_keys = ["2-1", "1-2"]
        elif r == 5:
            pool_keys = ["2-2"]
            
        for record_key in pool_keys:
            if record_key == "0-0":
                num_slots = 8
            elif record_key in {"1-0", "0-1", "1-1"}:
                num_slots = 4
            elif record_key in {"2-1", "1-2", "2-2"}:
                num_slots = 3
            elif record_key in {"2-0", "0-2"}:
                num_slots = 2
                
            for slot_idx in range(num_slots):
                stat_key = (r, record_key, slot_idx)
                
                if bo3_only:
                    m_fmt = "bo3"
                else:
                    m_fmt = "bo3" if record_key in {"2-0", "0-2", "2-1", "1-2", "2-2"} else "bo1"
                    
                matchup_rows = []
                outcomes = {}
                left_teams = set()
                right_teams = set()
                
                for (t_a, t_b), count in slot_matchups.get(stat_key, {}).items():
                    matchup_prob = count / iters
                    win_prob = probability_lookup(t_a, t_b, m_fmt)
                    matchup_rows.append({
                        "team_a": t_a,
                        "team_b": t_b,
                        "probability": matchup_prob,
                        "team_a_win_probability": win_prob
                    })
                    
                    if r == 1:
                        t_a_wins = slot_winners.get(stat_key, {}).get((t_a, t_b), 0)
                        outcomes[t_a] = t_a_wins / iters
                        outcomes[t_b] = (iters - t_a_wins) / iters
                    else:
                        outcomes[t_a] = outcomes.get(t_a, 0.0) + matchup_prob
                        outcomes[t_b] = outcomes.get(t_b, 0.0) + matchup_prob
                        
                    left_teams.add(t_a)
                    right_teams.add(t_b)
                    
                matchup_rows.sort(key=lambda m: m["probability"], reverse=True)
                
                label = f"{record_key} Match {slot_idx + 1}"
                if r == 1:
                    label = f"Match {slot_idx + 1}"
                    
                round_matches.append({
                    "round": f"round_{r}",
                    "pool": record_key,
                    "label": label,
                    "format": m_fmt.upper(),
                    "left": sorted(left_teams),
                    "right": sorted(right_teams),
                    "outcomes": outcomes,
                    "matchups": matchup_rows
                })
                
        rounds.append({
            "name": f"Round {r}",
            "matches": round_matches
        })
        
    champion_probabilities = [
        {"team": team, "probability": qualifications[team] / iters, "records": record_counts[team]}
        for team in sorted(qualifications, key=lambda t: qualifications[t], reverse=True)
    ]
    
    pickem_optimization = optimize_pickem(teams, run_records, iters)
    
    return rounds, champion_probabilities, pickem_optimization


def get_latest_git_commit():
    try:
        result = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=2,
            check=True,
        )
        commit = result.stdout.strip()
        return commit or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def bracket_simulation_payload(request):
    from config import (
        MC_ITERATIONS,
        MC_THRESHOLD,
        SWISS_LOWER_SEED_STARTS_VETO_PROB,
        SWISS_STAGE_ITERATIONS,
        SWISS_VETO_ITERATIONS,
    )
    from model.predict import SeriesPredictionCache, calculate_expected_series_win

    raw_teams = request.get("teams", [])
    if isinstance(raw_teams, str):
        teams = [part.strip() for part in re.split(r"[\n,]+", raw_teams) if part.strip()]
    else:
        teams = [str(team).strip() for team in raw_teams if str(team).strip()]

    bracket_format = str(request.get("format", "8")).lower().replace("team", "").strip()
    print(f"[DEBUG] bracket_simulation_payload format={request.get('format')} parsed_format={bracket_format} teams={teams}")
    if bracket_format in {"16", "16-team", "swiss", "16_team"}:
        team_count = 16
    elif bracket_format in {"6", "6-team", "6_team"}:
        team_count = 6
    elif bracket_format in {"4", "4-team", "4_team"}:
        team_count = 4
    else:
        team_count = 8

    if len(teams) != team_count:
        if team_count == 16:
            return {"error": "Enter exactly 16 teams for the Swiss stage simulation."}, HTTPStatus.BAD_REQUEST
        return {"error": f"Enter exactly {team_count} teams for a {team_count}-team playoff."}, HTTPStatus.BAD_REQUEST

    if len({team.casefold() for team in teams}) != len(teams):
        return {"error": "Each slot needs a unique team."}, HTTPStatus.BAD_REQUEST

    series_format = str(request.get("series_format", "bo3")).lower()
    if series_format not in {"bo1", "bo3", "bo5"}:
        series_format = "bo3"
    grand_final_format = str(request.get("grand_final_format", "bo5")).lower()
    if grand_final_format not in {"bo1", "bo3", "bo5"}:
        grand_final_format = "bo5"
    legacy_iters = request.get("iters")
    veto_default = SWISS_VETO_ITERATIONS if team_count == 16 else MC_ITERATIONS
    veto_iters = parse_positive_int(
        request.get("veto_iters", legacy_iters), veto_default, minimum=100, maximum=25000
    )
    threshold = parse_probability(request.get("threshold"), MC_THRESHOLD)
    predictor_context = get_playground_predictor_context()
    unmatched_teams = unmatched_bracket_teams(predictor_context, teams)
    if unmatched_teams:
        print(f"[Bracket Simulator] Warning: no match history for {', '.join(unmatched_teams)}")
    prediction_cache = SeriesPredictionCache(predictor_context)
    matchup_cache = {}

    def probability_lookup(team_a, team_b, match_format):
        key = (team_a, team_b, match_format)
        if key not in matchup_cache:
            extra_kwargs = {}
            if team_count == 16:
                extra_kwargs["major_rules"] = True
                lower_starts_prob = SWISS_LOWER_SEED_STARTS_VETO_PROB.get(match_format)
                if lower_starts_prob is not None:
                    # In Swiss pairings, team_a is always the higher seed.
                    extra_kwargs["team_a_starts_veto_prob"] = 1.0 - float(lower_starts_prob)
            result = calculate_expected_series_win(
                team_a,
                team_b,
                series_format=match_format,
                threshold=threshold,
                iters=veto_iters,
                starts_veto=None,
                cache=prediction_cache,
                **extra_kwargs,
            )
            matchup_cache[key] = float(result["expected_win_prob"])
        return matchup_cache[key]

    bo3_only = bool(request.get("bo3_only", False))
    pickem_optimization = None
    model_version = None
    swiss_iters = None
    if team_count == 16:
        from evaluation.shadow_ledger import get_latest_version_id

        try:
            model_version = get_latest_version_id()
        except (OSError, sqlite3.Error) as exc:
            print(f"[Bracket Simulator] Could not look up the model version: {exc}")
        swiss_iters = parse_positive_int(
            request.get("swiss_iters", legacy_iters), SWISS_STAGE_ITERATIONS, minimum=100, maximum=25000
        )
        rounds, champion_probabilities, pickem_optimization = simulate_swiss_stage(
            teams, series_format, threshold, swiss_iters, probability_lookup, bo3_only=bo3_only
        )
    elif team_count == 6:
        quarter_1 = bracket_match_payload("quarterfinal", "Quarter-final 1", {teams[2]: 1.0}, {teams[5]: 1.0}, series_format, probability_lookup)
        quarter_2 = bracket_match_payload("quarterfinal", "Quarter-final 2", {teams[3]: 1.0}, {teams[4]: 1.0}, series_format, probability_lookup)
        semi_1 = bracket_match_payload("semifinal", "Semi-final 1", {teams[0]: 1.0}, quarter_1["outcomes"], series_format, probability_lookup)
        semi_2 = bracket_match_payload("semifinal", "Semi-final 2", {teams[1]: 1.0}, quarter_2["outcomes"], series_format, probability_lookup)
        final = bracket_match_payload("final", "Grand final", semi_1["outcomes"], semi_2["outcomes"], grand_final_format, probability_lookup)
        rounds = [
            {"name": "Quarter-finals", "matches": [quarter_1, quarter_2]},
            {"name": "Semi-finals", "matches": [semi_1, semi_2]},
            {"name": "Grand final", "matches": [final]},
        ]
        champion_probabilities = [
            {"team": team, "probability": probability}
            for team, probability in sorted(final["outcomes"].items(), key=lambda item: item[1], reverse=True)
        ]
    elif team_count == 4:
        semi_1 = bracket_match_payload("semifinal", "Semi-final 1", {teams[0]: 1.0}, {teams[1]: 1.0}, series_format, probability_lookup)
        semi_2 = bracket_match_payload("semifinal", "Semi-final 2", {teams[2]: 1.0}, {teams[3]: 1.0}, series_format, probability_lookup)
        final = bracket_match_payload("final", "Grand final", semi_1["outcomes"], semi_2["outcomes"], grand_final_format, probability_lookup)
        rounds = [
            {"name": "Semi-finals", "matches": [semi_1, semi_2]},
            {"name": "Grand final", "matches": [final]},
        ]
        champion_probabilities = [
            {"team": team, "probability": probability}
            for team, probability in sorted(final["outcomes"].items(), key=lambda item: item[1], reverse=True)
        ]
    else:
        quarters = [
            bracket_match_payload("quarterfinal", f"Quarter-final {index + 1}", {teams[index * 2]: 1.0}, {teams[index * 2 + 1]: 1.0}, series_format, probability_lookup)
            for index in range(4)
        ]
        semi_1 = bracket_match_payload("semifinal", "Semi-final 1", quarters[0]["outcomes"], quarters[1]["outcomes"], series_format, probability_lookup)
        semi_2 = bracket_match_payload("semifinal", "Semi-final 2", quarters[2]["outcomes"], quarters[3]["outcomes"], series_format, probability_lookup)
        final = bracket_match_payload("final", "Grand final", semi_1["outcomes"], semi_2["outcomes"], grand_final_format, probability_lookup)
        rounds = [
            {"name": "Quarter-finals", "matches": quarters},
            {"name": "Semi-finals", "matches": [semi_1, semi_2]},
            {"name": "Grand final", "matches": [final]},
        ]
        champion_probabilities = [
            {"team": team, "probability": probability}
            for team, probability in sorted(final["outcomes"].items(), key=lambda item: item[1], reverse=True)
        ]
        pickem_optimization = optimize_playoff_pickem(
            teams, series_format, grand_final_format, probability_lookup
        )

    return {
        "format": team_count,
        "settings": {
            "series_format": series_format,
            "grand_final_format": grand_final_format,
            # The previous Swiss dashboard uses iterations to normalize its record counts.
            "iterations": swiss_iters if team_count == 16 else veto_iters,
            "veto_iterations": veto_iters,
            "swiss_iterations": swiss_iters,
            "threshold": threshold,
            "bo3_only": bo3_only,
        },
        "teams": teams,
        "rounds": rounds,
        "champion_probabilities": champion_probabilities,
        "pickem_optimization": pickem_optimization,
        "matchup_count": len(matchup_cache),
        "unmatched_teams": unmatched_teams,
        "warning": unmatched_teams_warning(unmatched_teams),
        "code_commit": get_latest_git_commit(),
        "model_version": model_version,
    }, HTTPStatus.OK


def unmatched_bracket_teams(predictor_context, teams):
    """Returns entered teams that have no map history, so the model can only guess."""
    from model.predict import normalize_name

    histories = getattr(predictor_context, "gen_histories", None)
    if not isinstance(histories, dict):
        return []
    return [team for team in teams if not histories.get(normalize_name(team))]


def unmatched_teams_warning(unmatched_teams):
    if not unmatched_teams:
        return None
    noun = "team has" if len(unmatched_teams) == 1 else "teams have"
    return (
        f"{len(unmatched_teams)} {noun} no match history: {', '.join(unmatched_teams)}. "
        "Their odds are unreliable. Check the spelling against HLTV, or add an alias "
        "in data/liquipedia_team_aliases.csv."
    )


def _load_liquipedia_event_aliases(event_url):
    """Read local event_path, alias, team rows for an event and its subpages."""
    if not LIQUIPEDIA_ALIASES_PATH.exists():
        return {}

    page_path = unquote(urlparse(event_url).path).replace(" ", "_").rstrip("/").casefold()
    aliases = {}
    with LIQUIPEDIA_ALIASES_PATH.open(encoding="utf-8-sig", newline="") as alias_file:
        rows = csv.DictReader(alias_file)
        if not {"event_path", "alias", "team"}.issubset(rows.fieldnames or ()):
            raise ValueError("Liquipedia team aliases CSV must have event_path, alias, and team columns.")

        for row in rows:
            event_path = (row["event_path"] or "").strip().replace(" ", "_").rstrip("/").casefold()
            alias = (row["alias"] or "").strip()
            team = (row["team"] or "").strip()
            if event_path and alias and team and (page_path == event_path or page_path.startswith(event_path + "/")):
                aliases[alias] = team
    return aliases


def _normalize_liquipedia_team(name):
    words = re.sub(r"[^A-Z0-9\s]", "", name.upper()).split()
    noise = {"TEAM", "ESPORTS", "GAMING", "CLUB", "SQUAD", "GAMERS", "ORGANIZATION", "CLAN"}
    return "".join(word for word in words if word not in noise)


# Liquipedia display names or page titles keyed by their normalized form, mapped to HLTV names.
LIQUIPEDIA_GLOBAL_ALIASES = {
    "100T": "100 Thieves",
    # Liquipedia lists 1win as "1w Team" (displayed as "1W"); HLTV keeps "1win".
    "1W": "1win",
    "CW": "Chinggis Warriors",
    "EF": "Eternal Fire",
    "FLY": "FlyQuest",
    "LVG": "Lynn Vision",
    "MONGOLZ": "The MongolZ",
    "NAVI": "Natus Vincere",
    "NIP": "Ninjas in Pyjamas",
}


def _canonicalize_cached_teams(event_url, teams):
    """Re-applies the current aliases to cached teams so alias fixes reach older imports."""
    try:
        event_aliases = _load_liquipedia_event_aliases(event_url)
    except (OSError, ValueError):
        event_aliases = {}
    normalize = _normalize_liquipedia_team
    event_aliases = {normalize(alias): name for alias, name in event_aliases.items()}
    resolved = [
        event_aliases.get(normalize(team)) or LIQUIPEDIA_GLOBAL_ALIASES.get(normalize(team)) or team
        for team in teams
    ]
    return resolved if _valid_swiss_teams(resolved) else teams


def _liquipedia_round_one_seeds(soup, db_names, event_aliases=None):
    normalize = _normalize_liquipedia_team
    db_by_name = {normalize(name): name for name in sorted(db_names)}
    event_aliases = {normalize(alias): name for alias, name in (event_aliases or {}).items()}
    aliases = LIQUIPEDIA_GLOBAL_ALIASES

    def resolve_team(cell):
        # The matchlist often displays an abbreviation while the team link has the full name.
        link = cell.select_one(".team-template-text a[title], .team-template-image-icon a[title]")
        link = link or cell.select_one("a[title]")
        text = cell.select_one(".team-template-text") or cell
        icon = cell.select_one(".team-template-team-icon[data-highlightingclass]")
        labels = [
            link.get("title", "") if link else "",
            cell.get("aria-label", ""),
            icon["data-highlightingclass"] if icon else "",
            text.get_text(" ", strip=True),
        ]

        placeholders = {"", "BYE", "TBD", "TOBEDETERMINED", "TBDTOBEDETERMINED"}
        candidates = [label.strip() for label in labels if normalize(label) not in placeholders]
        for label in candidates:
            if name := event_aliases.get(normalize(label)):
                return db_by_name.get(normalize(name), name)
        for label in candidates:
            if name := db_by_name.get(normalize(label)):
                return name
        for label in candidates:
            if name := aliases.get(normalize(label)):
                return db_by_name.get(normalize(name), name)
        return candidates[0] if candidates else ""

    matchlist = next(
        (
            table for table in soup.select(".brkts-matchlist")
            if (title := table.select_one(".brkts-matchlist-title"))
            and re.match(r"^Round\s+1\s+Matches\b", title.get_text(" ", strip=True), re.IGNORECASE)
        ),
        None,
    )
    if matchlist:
        opening_matches = [
            row.select(".brkts-matchlist-opponent")
            for row in matchlist.select(".brkts-matchlist-match")
        ]
        if len(opening_matches) != 8 or any(len(pair) != 2 for pair in opening_matches):
            raise ValueError("The Liquipedia Round 1 match list must contain eight two-team matches.")
    else:
        swiss_table = soup.select_one("table.swisstable")
        if swiss_table is None:
            raise ValueError("Could not find the Round 1 match list or Swiss standings on the Liquipedia page.")

        team_rows = [
            row.find_all(["th", "td"], recursive=False)
            for row in swiss_table.find_all("tr")[1:]
        ]
        team_rows = [cells for cells in team_rows if len(cells) >= 7]
        if len(team_rows) != 16:
            raise ValueError(f"Found {len(team_rows)} teams in the Swiss table. Only 16-team Swiss stages are supported.")
        opening_matches = [(cells[1], cells[6]) for cells in team_rows[:8]]

    def _record_seed_rank(ranks, cell, rank):
        resolved = resolve_team(cell)
        if not resolved:
            return False
        ranks[resolved.casefold()] = rank
        aria = (cell.get("aria-label") or "").strip()
        if aria:
            aria_resolved = db_by_name.get(normalize(aria), aria)
            ranks.setdefault(aria_resolved.casefold(), rank)
            ranks.setdefault(aria.casefold(), rank)
        return True

    def _extract_seed_ranks():
        # 1. Check modern (.standings-swiss table) or legacy (table.swisstable) Swiss standings table.
        swiss_table = soup.select_one(".standings-swiss table, table.swisstable")
        if swiss_table is not None:
            all_rows = swiss_table.find_all("tr")
            if len(all_rows) >= 17:
                headers = [
                    cell.get_text(" ", strip=True).casefold()
                    for cell in all_rows[0].find_all(["th", "td"], recursive=False)
                ]
                seed_col = next((i for i, h in enumerate(headers) if "seed" in h), None)
                team_col = next(
                    (i for i, h in enumerate(headers) if "team" in h or "participant" in h),
                    1,
                )
                wl_col = next(
                    (
                        i
                        for i, h in enumerate(headers)
                        if h in {"w-l", "w–l", "record", "score", "match", "matches"}
                    ),
                    None,
                )
                data_rows = [
                    row.find_all(["th", "td"], recursive=False)
                    for row in all_rows[1:]
                ]
                data_rows = [cells for cells in data_rows if len(cells) > max(team_col, seed_col or 0)]
                if len(data_rows) == 16:
                    if seed_col is not None:
                        ranks = {}
                        seen_seeds = set()
                        for cells in data_rows:
                            seed_match = re.search(r"\d+", cells[seed_col].get_text(" ", strip=True))
                            if seed_match and _record_seed_rank(ranks, cells[team_col], int(seed_match.group(0))):
                                seen_seeds.add(int(seed_match.group(0)))
                        if len(seen_seeds) == 16:
                            return ranks
                    unplayed = True
                    if wl_col is not None:
                        for cells in data_rows:
                            wl_text = re.sub(r"\s+", "", cells[wl_col].get_text(" ", strip=True))
                            if wl_text and wl_text not in {"0-0", "0–0", "-", "—"}:
                                unplayed = False
                                break
                    if unplayed and seed_col is None and wl_col is not None:
                        ranks = {}
                        matched = 0
                        for idx, cells in enumerate(data_rows, start=1):
                            if _record_seed_rank(ranks, cells[team_col], idx):
                                matched += 1
                        if matched == 16:
                            return ranks

        # 2. Fallback: Participants .teamcard blocks (Liquipedia lists participants in seed order).
        teamcards = soup.select(".teamcard")
        if len(teamcards) == 16:
            ranks = {}
            matched = 0
            for idx, card in enumerate(teamcards, start=1):
                header = card.select_one("center") or card
                if _record_seed_rank(ranks, header, idx):
                    matched += 1
            if matched == 16:
                return ranks
        return {}

    # The simulator pairs seed 1 with 9, seed 2 with 10, and so on.
    pairs = [(resolve_team(left), resolve_team(right)) for left, right in opening_matches]
    if any(not left or not right for left, right in pairs):
        raise ValueError("The Liquipedia Round 1 matchups are incomplete. All 16 teams are required.")

    seed_ranks = _extract_seed_ranks()
    if seed_ranks and all(
        left.casefold() in seed_ranks and right.casefold() in seed_ranks
        for left, right in pairs
    ):
        oriented_pairs = [
            (left, right) if seed_ranks[left.casefold()] <= seed_ranks[right.casefold()] else (right, left)
            for left, right in pairs
        ]
        pairs = sorted(oriented_pairs, key=lambda pair: seed_ranks[pair[0].casefold()])

    seeds = [left for left, _ in pairs] + [right for _, right in pairs]
    if len({name.casefold() for name in seeds}) != 16:
        raise ValueError("The Liquipedia Round 1 matchups must contain 16 distinct teams.")
    return seeds


liquipedia_links_lock = threading.Lock()


def liquipedia_stage_links(event_url):
    try:
        url = urlparse(event_url)
    except ValueError:
        return [event_url]
    event_path, _, stage = url.path.rstrip("/").rpartition("/")
    stage_names = ("Stage_1", "Stage_2", "Stage_3")
    if not event_path.startswith("/counterstrike/") or stage not in stage_names:
        return [event_url]

    event_base = url._replace(path=event_path, params="", query="", fragment="").geturl()
    return [event_url if name == stage else f"{event_base}/{name}" for name in stage_names]


def _validate_liquipedia_url(event_url: str):
    url = urlparse(event_url)
    if (
        url.scheme not in {"http", "https"}
        or url.netloc.lower() not in {"liquipedia.net", "www.liquipedia.net"}
        or not url.path.startswith("/counterstrike/")
        or not url.path.removeprefix("/counterstrike/").strip("/")
    ):
        raise ValueError("Invalid Liquipedia event URL format. Please provide a valid Counter-Strike Liquipedia link.")
    return url


def _valid_swiss_teams(teams):
    if not isinstance(teams, list) or len(teams) != 16:
        return False
    cleaned = [team.strip() for team in teams if isinstance(team, str) and team.strip()]
    return len(cleaned) == 16 and len({team.casefold() for team in cleaned}) == 16


def load_liquipedia_cache():
    try:
        data = json.loads(LIQUIPEDIA_LINKS_PATH.read_text(encoding="utf-8"))
    except (FileNotFoundError, ValueError):
        return [], {}
    if isinstance(data, list):
        # Older caches stored imported URLs and generated their sibling shortcuts in the browser.
        stage_links = []
        for link in data:
            if isinstance(link, str):
                stage_links.extend(liquipedia_stage_links(link))
        return list(dict.fromkeys(stage_links)), {}
    if not isinstance(data, dict):
        return [], {}
    raw_links = data.get("links")
    links = [link for link in raw_links if isinstance(link, str)] if isinstance(raw_links, list) else []
    raw_matchups = data.get("matchups")
    matchups = {}
    if isinstance(raw_matchups, dict):
        for link, teams in raw_matchups.items():
            if isinstance(link, str) and _valid_swiss_teams(teams):
                matchups[link] = [team.strip() for team in teams]
    return links, matchups


def load_liquipedia_links():
    links, _ = load_liquipedia_cache()
    return links


def write_liquipedia_cache(links, matchups=None):
    LIQUIPEDIA_LINKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {"links": links}
    if matchups:
        cached = {
            link: [team.strip() for team in teams]
            for link, teams in matchups.items()
            if link in links and _valid_swiss_teams(teams)
        }
        if cached:
            payload["matchups"] = cached
    pending = LIQUIPEDIA_LINKS_PATH.with_suffix(".json.tmp")
    pending.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    pending.replace(LIQUIPEDIA_LINKS_PATH)


def write_liquipedia_links(links):
    write_liquipedia_cache(links)


def save_liquipedia_link(event_url, teams=None):
    with liquipedia_links_lock:
        saved_links, matchups = load_liquipedia_cache()
        stage_links = liquipedia_stage_links(event_url)
        if any(link in saved_links for link in stage_links):
            stage_links = [link for link in stage_links if link == event_url or link in saved_links]
        updated_links = stage_links + [link for link in saved_links if link not in stage_links]
        if teams is not None and _valid_swiss_teams(teams):
            matchups[event_url] = [team.strip() for team in teams]
        write_liquipedia_cache(updated_links, matchups)
        return updated_links


def remove_liquipedia_link(event_url):
    with liquipedia_links_lock:
        links, matchups = load_liquipedia_cache()
        remaining_links = [link for link in links if link != event_url]
        had_matchups = event_url in matchups
        if had_matchups:
            matchups.pop(event_url, None)
        if remaining_links != links or had_matchups:
            write_liquipedia_cache(remaining_links, matchups)
        return remaining_links


def scrape_liquipedia_event_teams(event_url: str):
    """Fetch a Liquipedia event page and import its 16-team Swiss opening round."""
    _validate_liquipedia_url(event_url)

    from bs4 import BeautifulSoup
    from ingestion.hltv_client import HLTVClient

    event_aliases = _load_liquipedia_event_aliases(event_url)
    client = HLTVClient()
    try:
        db_names = set()
        if CLEAN_MAPS_PATH.exists():
            import pandas as pd

            try:
                df = pd.read_parquet(CLEAN_MAPS_PATH)
                for col in ("team_a_name", "team_b_name"):
                    if col in df.columns:
                        db_names.update(str(n) for n in df[col].dropna().unique())
            except Exception as e:
                print(f"[Liquipedia Scraper] Warning: could not load database team names: {e}")

        client.start()
        print(f"[Liquipedia Scraper] Navigating to: {event_url}")
        client.driver.get(event_url)
        time.sleep(5)

        soup = BeautifulSoup(client.driver.page_source, "html.parser")
        return _liquipedia_round_one_seeds(soup, db_names, event_aliases)
    finally:
        client.stop()


def liquipedia_event_teams_payload(request):
    """
    Payload wrapper for parsing and retrieving Liquipedia event teams.
    """
    event_url = str(request.get("url", "")).strip()
    if not event_url:
        return {"error": "Please enter a Liquipedia event link."}, HTTPStatus.BAD_REQUEST

    try:
        _validate_liquipedia_url(event_url)
    except ValueError as exc:
        return {"error": str(exc)}, HTTPStatus.BAD_REQUEST

    force_refresh = bool(request.get("refresh"))
    if not force_refresh:
        try:
            with liquipedia_links_lock:
                saved_links, matchups = load_liquipedia_cache()
        except OSError:
            saved_links, matchups = [], {}
        cached_teams = matchups.get(event_url)
        if cached_teams is None:
            normalized_url = event_url.rstrip("/")
            cached_teams = next(
                (teams for link, teams in matchups.items() if link.rstrip("/") == normalized_url),
                None,
            )
        if cached_teams is not None:
            return {
                "teams": _canonicalize_cached_teams(event_url, cached_teams),
                "saved_links": saved_links,
                "cached_links": [link for link in saved_links if link in matchups],
                "cached": True,
            }, HTTPStatus.OK

    try:
        teams = scrape_liquipedia_event_teams(event_url)
    except ValueError as exc:
        return {"error": str(exc)}, HTTPStatus.BAD_REQUEST
    except Exception as exc:
        import traceback
        traceback.print_exc()
        return {"error": f"Failed to retrieve Liquipedia teams: {str(exc)}"}, HTTPStatus.INTERNAL_SERVER_ERROR

    result = {"teams": teams, "cached": False}
    try:
        saved_links = save_liquipedia_link(event_url, teams=teams)
        with liquipedia_links_lock:
            _, matchups = load_liquipedia_cache()
        result["saved_links"] = saved_links
        result["cached_links"] = [link for link in saved_links if link in matchups]
    except OSError as exc:
        print(f"[Liquipedia Scraper] Could not save event link: {exc}")
        result["warning"] = "Teams imported, but the Liquipedia link and matchups could not be saved."
    return result, HTTPStatus.OK


def playground_prediction_payload(request):
    from config import MC_ITERATIONS, MC_THRESHOLD
    from model import veto_sim
    from model.forfeit import polymarket_fair_probs, predict_forfeit_probability
    from model.predict import (
        calculate_expected_series_win,
        combine_probs,
        get_win_probabilities,
        normalize_name,
        scoreline_probabilities,
    )

    team_a_raw = str(request.get("team_a", "")).strip()
    team_b_raw = str(request.get("team_b", "")).strip()
    if not team_a_raw or not team_b_raw:
        return {"error": "Enter both teams."}, HTTPStatus.BAD_REQUEST

    series_format = str(request.get("format", "bo3")).lower()
    if series_format not in {"bo1", "bo3", "bo5"}:
        series_format = "bo3"
    bo = int(series_format.replace("bo", ""))
    iters = parse_positive_int(request.get("iters"), MC_ITERATIONS, minimum=100, maximum=25000)
    threshold = parse_probability(request.get("threshold"), MC_THRESHOLD)

    team_a_id = normalize_name(team_a_raw)
    team_b_id = normalize_name(team_b_raw)
    pick_first = parse_team_choice(request.get("pick_first"), team_a_id, team_b_id)

    maps, unknown_maps = normalize_map_names(request.get("maps", ""))
    if series_format == "bo1":
        maps = []
    if unknown_maps:
        return {"error": f"Unknown map name: {', '.join(unknown_maps)}."}, HTTPStatus.BAD_REQUEST
    if maps and len(maps) < bo:
        return {"error": f"Not enough maps provided. {series_format.upper()} requires {bo} maps."}, HTTPStatus.BAD_REQUEST
    if len(maps) > bo:
        return {"error": f"{series_format.upper()} accepts at most {bo} maps."}, HTTPStatus.BAD_REQUEST

    single_map = str(request.get("single_map", "")).strip()
    single_maps, unknown_single = normalize_map_names(single_map)
    if unknown_single:
        return {"error": f"Unknown map name: {', '.join(unknown_single)}."}, HTTPStatus.BAD_REQUEST
    single_map = single_maps[0] if single_maps and series_format == "bo1" else None
    single_picker = parse_team_choice(request.get("single_picker"), team_a_id, team_b_id)

    ctx = get_playground_predictor_context()
    veto_df = veto_sim.load_data()
    stats_a = veto_sim.get_team_stats(team_a_id, veto_df)
    stats_b = veto_sim.get_team_stats(team_b_id, veto_df)

    veto_payload = simulate_veto_actions(
        stats_a, stats_b, team_a_raw, team_b_raw, series_format, iters, pick_first
    )

    map_prediction = None
    if single_map:
        picker_override = "neutral"
        if single_picker == "a":
            picker_override = "team_a"
        elif single_picker == "b":
            picker_override = "team_b"
        prob = get_win_probabilities(ctx, team_a_id, team_b_id, [single_map], picker_override=picker_override)[0]
        map_prediction = {
            "map": single_map,
            "team_a_probability": prob,
            "team_b_probability": 1 - prob,
            "picker": "team_a" if single_picker == "a" else "team_b" if single_picker == "b" else "neutral",
        }

    series_map_details = []
    if series_format == "bo1" and single_map and map_prediction:
        series_prob = map_prediction["team_a_probability"]
        score_probabilities = scoreline_probabilities([series_prob], bo)
        starter_label = "50/50" if pick_first is None else team_a_raw if pick_first == "a" else team_b_raw
        sequence_source = "provided"
        map_sequences = [{"maps": [single_map], "probability": 1.0, "count": None}]
        series_map_details = [
            {
                "map": single_map,
                "team_a_probability": map_prediction["team_a_probability"],
                "team_b_probability": map_prediction["team_b_probability"],
                "picker": map_prediction["picker"],
            }
        ]
    elif maps:
        if pick_first in {"a", "b"}:
            map_probs = get_win_probabilities(ctx, team_a_id, team_b_id, maps, veto_starter=pick_first)
            series_prob = combine_probs(map_probs, bo)
            score_probabilities = scoreline_probabilities(map_probs, bo)
            starter_label = team_a_raw if pick_first == "a" else team_b_raw
        else:
            map_probs_a = get_win_probabilities(ctx, team_a_id, team_b_id, maps, veto_starter="a")
            map_probs_b = get_win_probabilities(ctx, team_a_id, team_b_id, maps, veto_starter="b")
            series_prob = (combine_probs(map_probs_a, bo) + combine_probs(map_probs_b, bo)) / 2
            score_probs_a = scoreline_probabilities(map_probs_a, bo)
            score_probs_b = scoreline_probabilities(map_probs_b, bo)
            score_probabilities = {
                score: (score_probs_a.get(score, 0) + score_probs_b.get(score, 0)) / 2
                for score in score_probs_a.keys()
            }
            map_probs = [(a + b) / 2 for a, b in zip(map_probs_a, map_probs_b)]
            starter_label = "50/50"
        sequence_source = "provided"
        map_sequences = [{"maps": maps, "probability": 1.0, "count": None}]
        for index, (map_name, prob) in enumerate(zip(maps, map_probs)):
            picker = "neutral"
            if pick_first in {"a", "b"}:
                if bo == 3:
                    if index == 0:
                        picker = "team_a" if pick_first == "a" else "team_b"
                    elif index == 1:
                        picker = "team_b" if pick_first == "a" else "team_a"
                elif bo == 5:
                    if index in {0, 2}:
                        picker = "team_a" if pick_first == "a" else "team_b"
                    elif index in {1, 3}:
                        picker = "team_b" if pick_first == "a" else "team_a"
            series_map_details.append(
                {
                    "map": map_name,
                    "team_a_probability": prob,
                    "team_b_probability": 1 - prob,
                    "picker": picker,
                }
            )
    else:
        results = calculate_expected_series_win(
            team_a_raw,
            team_b_raw,
            series_format=series_format,
            threshold=threshold,
            iters=iters,
            starts_veto=pick_first,
            ctx=ctx,
        )
        series_prob = results["expected_win_prob"]
        score_probabilities = results.get("score_probabilities", {})
        map_probs = []
        starter_label = team_a_raw if pick_first == "a" else team_b_raw if pick_first == "b" else "50/50"
        sequence_source = "simulated"
        map_sequences = top_map_sequences(results["sequence_counts"], iters)

    scorelines = []
    for score, probability in score_probabilities.items():
        team_a_maps, team_b_maps = [int(part) for part in score.split("-", 1)]
        scorelines.append(
            {
                "score": score,
                "probability": probability,
                "winner": "team_a" if team_a_maps > team_b_maps else "team_b",
            }
        )

    forfeit = {"available": False, "error": None}
    try:
        forfeit_ctx = get_playground_forfeit_context()
        rank_a = ctx.latest_ranks.get(team_a_id, {}).get("world")
        rank_b = ctx.latest_ranks.get(team_b_id, {}).get("world")
        settlement_match = {
            "team1": team_a_raw,
            "team2": team_b_raw,
            "event": str(request.get("event", "Manual prediction") or "Manual prediction"),
            "format": series_format,
            "is_lan": bool(request.get("is_lan", False)),
            "team1_rank": rank_a,
            "team2_rank": rank_b,
        }
        forfeit_prob = predict_forfeit_probability(settlement_match, forfeit_ctx)
        fair_a, fair_b = polymarket_fair_probs(series_prob, forfeit_prob)
        forfeit = {
            "available": True,
            "probability": forfeit_prob,
            "fair_team_a": fair_a,
            "fair_team_b": fair_b,
        }
    except Exception as exc:
        forfeit["error"] = str(exc)

    return {
        "teams": {"team_a": team_a_raw, "team_b": team_b_raw, "team_a_id": team_a_id, "team_b_id": team_b_id},
        "settings": {
            "format": series_format,
            "iterations": iters,
            "threshold": threshold,
            "pick_first": starter_label,
            "sequence_source": sequence_source,
        },
        "map_prediction": map_prediction,
        "series_prediction": {
            "team_a_probability": series_prob,
            "team_b_probability": 1 - series_prob,
            "maps": series_map_details,
            "map_sequences": map_sequences,
            "scorelines": scorelines,
        },
        "veto": veto_payload,
        "forfeit": forfeit,
        "team_stats": {
            "team_a": natural_team_profile(ctx, team_a_id, team_a_raw, stats_a, opponent_id=team_b_id),
            "team_b": natural_team_profile(ctx, team_b_id, team_b_raw, stats_b, opponent_id=team_a_id),
        },
    }, HTTPStatus.OK


def escape_html(value):
    return (
        str(value)
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def render_team_placeholder_svg(letter=""):
    cleaned = "".join(ch for ch in str(letter or "").strip() if ch.isprintable())
    glyph = escape_html(cleaned[:1].upper() if cleaned else "?")
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64" role="img" aria-label="Team placeholder">'
        "<defs>"
        '<linearGradient id="shieldBg" x1="0" y1="0" x2="1" y2="1">'
        '<stop offset="0%" stop-color="#1f2b38"/>'
        '<stop offset="100%" stop-color="#111820"/>'
        "</linearGradient>"
        "</defs>"
        '<path d="M32 4 L54 12 V31 C54 45.5 44.5 55.2 32 60 C19.5 55.2 10 45.5 10 31 V12 Z" '
        'fill="url(#shieldBg)" stroke="#334155" stroke-width="2.5" stroke-linejoin="round"/>'
        '<path d="M32 9.5 L49 15.8 V30.8 C49 42.3 41.5 50.2 32 54.2 C22.5 50.2 15 42.3 15 30.8 V15.8 Z" '
        'fill="none" stroke="#65d1b4" stroke-opacity="0.22" stroke-width="1.5" stroke-linejoin="round"/>'
        '<text x="32" y="34" text-anchor="middle" dominant-baseline="central" '
        'fill="#eef4f8" font-family="system-ui, -apple-system, Segoe UI, sans-serif" '
        f'font-size="26" font-weight="700">{glyph}</text>'
        "</svg>"
    )


class DashboardHandler(BaseHTTPRequestHandler):
    server_version = "CS2Dashboard/1.0"

    def handle(self):
        try:
            super().handle()
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            pass

    def log_message(self, fmt, *args):
        print(f"{self.address_string()} - {fmt % args}")

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/":
            self.serve_dashboard()
        elif path == "/favicon.ico":
            if FAVICON_PATH.exists() and FAVICON_PATH.is_file():
                self.serve_file(FAVICON_PATH)
            else:
                self.send_error(HTTPStatus.NOT_FOUND, "Not found")
        elif path == "/dynamic-svg/teamplaceholder":
            letter = parse_qs(parsed.query).get("letter", [""])[0]
            self.serve_team_placeholder_svg(letter)
        elif path == "/api/model-info":
            self.send_json(model_info_payload())
        elif path == "/api/playground/options":
            try:
                self.send_json(playground_options_payload())
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
        elif path == "/api/retrain/status":
            self.send_json(retrain_job.snapshot())
        elif path == "/api/retrain/events":
            self.serve_retrain_events()
        elif path == "/api/scraper/status":
            self.send_json(scraper_job.snapshot())
        elif path == "/api/scraper/events":
            self.serve_scraper_events()
        elif path == "/reports/latest-predictions":
            report = latest_prediction_report()
            if report:
                self.serve_prediction_report(report)
            else:
                self.send_html_message("No prediction report found", "Run model.automate_predictions to create one.")
        elif path == "/reports/performance":
            report = existing_performance_report()
            if report:
                self.serve_file(report)
            else:
                self.send_html_message(
                    "No performance report found",
                    "Click Refresh on the Performance tab to generate one.",
                )
        elif path.startswith("/static/"):
            self.serve_static(path)
        elif path.startswith("/reports/"):
            self.serve_reports_file(path)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/retrain":
            started = retrain_job.start()
            status = HTTPStatus.ACCEPTED if started else HTTPStatus.CONFLICT
            self.send_json(retrain_job.snapshot(), status=status)
        elif path in {"/api/scraper/run-once", "/api/scraper/start-loop"}:
            payload = self.read_request_json()
            settings = scraper_job.coerce_settings(payload)
            mode = "loop" if path.endswith("start-loop") else "once"
            started = scraper_job.start(mode, settings)
            status = HTTPStatus.ACCEPTED if started else HTTPStatus.CONFLICT
            self.send_json(scraper_job.snapshot(), status=status)
        elif path == "/api/scraper/stop":
            stopped = scraper_job.stop()
            status = HTTPStatus.ACCEPTED if stopped else HTTPStatus.CONFLICT
            self.send_json(scraper_job.snapshot(), status=status)
        elif path == "/api/performance-refresh":
            report = generate_performance_report()
            self.send_json({"report_url": f"/reports/{report.name}"})
        elif path == "/api/playground/predict":
            try:
                payload = self.read_request_json()
                result, status = playground_prediction_payload(payload)
                self.send_json(result, status=status)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
        elif path == "/api/bracket/simulate":
            try:
                payload = self.read_request_json()
                print(f"[DEBUG] Raw incoming /api/bracket/simulate JSON payload: {payload}")
                result, status = bracket_simulation_payload(payload)
                self.send_json(result, status=status)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
        elif path == "/api/liquipedia/event-teams":
            try:
                payload = self.read_request_json()
                result, status = liquipedia_event_teams_payload(payload)
                self.send_json(result, status=status)
            except Exception as exc:
                self.send_json({"error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
        else:
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_DELETE(self):
        if urlparse(self.path).path != "/api/liquipedia/saved-links":
            self.send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

        try:
            payload = self.read_request_json()
        except ValueError:
            payload = None
        event_url = payload.get("url") if isinstance(payload, dict) else None
        if not isinstance(event_url, str) or not event_url.strip():
            self.send_json({"error": "Please specify a saved Liquipedia link."}, status=HTTPStatus.BAD_REQUEST)
            return

        try:
            links = remove_liquipedia_link(event_url)
            with liquipedia_links_lock:
                _, matchups = load_liquipedia_cache()
            cached_links = [link for link in links if link in matchups]
        except OSError as exc:
            print(f"[Liquipedia Scraper] Could not remove saved link: {exc}")
            self.send_json({"error": "Could not remove the saved Liquipedia link."}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
            return
        self.send_json({"saved_links": links, "cached_links": cached_links})

    def serve_dashboard(self):
        html = TEMPLATE_PATH.read_text(encoding="utf-8")
        prediction = latest_prediction_report()
        prediction_label = prediction.name if prediction else "No prediction report found"
        html = html.replace("__PREDICTION_REPORT_LABEL__", escape_html(prediction_label))
        try:
            with liquipedia_links_lock:
                saved_links, matchups = load_liquipedia_cache()
        except OSError:
            saved_links, matchups = [], {}
        cached_links = [link for link in saved_links if link in matchups]
        escaped_links = escape_html(json.dumps(saved_links))
        escaped_cached = escape_html(json.dumps(cached_links))
        html = html.replace('data-saved-links="[]"', f'data-saved-links="{escaped_links}"', 1)
        html = html.replace('data-cached-links="[]"', f'data-cached-links="{escaped_cached}"', 1)
        html = html.replace('data-code-commit=""', f'data-code-commit="{escape_html(get_latest_git_commit())}"', 1)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

    def serve_static(self, request_path):
        relative = request_path.removeprefix("/static/").replace("/", os.sep)
        self.serve_safe_path(STATIC_DIR, relative)

    def serve_reports_file(self, request_path):
        relative = request_path.removeprefix("/reports/").replace("/", os.sep)
        self.serve_safe_path(REPORTS_DIR, relative)

    def serve_prediction_report(self, path):
        html = path.read_text(encoding="utf-8")
        replacements = {
            "--bg-color: #0f172a;": "--bg-color: #0d1117;",
            "--card-bg: #1e293b;": "--card-bg: #151b23;",
            "--text-dim: #94a3b8;": "--text-dim: #94a3ad;",
            "--accent-primary: #38bdf8;": "--accent-primary: #65d1b4;",
            "--accent-secondary: #818cf8;": "--accent-secondary: #f4c95d;",
            "--gold: #fbbf24;": "--gold: #f4c95d;",
            "--toggle-bg: #334155;": "--toggle-bg: #1b2430;",
            "background: #0f172a;": "background: #111820;",
            "background: #0f172a; ": "background: #111820; ",
            "<title>CS2 Series Predictions</title>": "<title>Upcoming Match Report</title>",
            "<h1>CS2 Predictor Pro</h1>": "<h1>Upcoming Match Report</h1>",
            """h1 { 
            font-weight: 800; 
            font-size: 2rem; 
            background: linear-gradient(to right, var(--accent-primary), var(--accent-secondary)); 
            -webkit-background-clip: text; 
            background-clip: text;
            -webkit-text-fill-color: transparent; 
        }""": """h1 { 
            font-weight: 800; 
            font-size: 2rem; 
            color: var(--text-main);
        }""",
        }
        for old, new in replacements.items():
            html = html.replace(old, new)

        body = html.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def serve_safe_path(self, root, relative):
        target = (root / relative).resolve()
        try:
            target.relative_to(root.resolve())
        except ValueError:
            self.send_error(HTTPStatus.FORBIDDEN, "Forbidden")
            return
        if not target.exists() or not target.is_file():
            self.send_error(HTTPStatus.NOT_FOUND, "File not found")
            return
        self.serve_file(target)

    def serve_file(self, path):
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with path.open("rb") as handle:
            self.wfile.write(handle.read())

    def serve_team_placeholder_svg(self, letter):
        body = render_team_placeholder_svg(letter).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "image/svg+xml; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "public, max-age=86400")
        self.end_headers()
        self.wfile.write(body)

    def send_html_message(self, title, body):
        html = (
            "<!DOCTYPE html><html><head><meta charset='utf-8'>"
            "<style>body{font-family:system-ui;background:#0d1117;color:#eef4f8;padding:28px}</style>"
            f"<title>{escape_html(title)}</title></head><body><h1>{escape_html(title)}</h1>"
            f"<p>{escape_html(body)}</p></body></html>"
        )
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.end_headers()
        self.wfile.write(html.encode("utf-8"))

    def read_request_json(self):
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def send_json(self, payload, status=HTTPStatus.OK):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def serve_retrain_events(self):
        subscriber = retrain_job.subscribe()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.write_event("status", retrain_job.snapshot())

        try:
            while True:
                try:
                    message = subscriber.get(timeout=2)
                    self.write_event(message["event"], message["payload"])
                except queue.Empty:
                    self.write_event("heartbeat", retrain_job.snapshot())
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            retrain_job.unsubscribe(subscriber)

    def serve_scraper_events(self):
        subscriber = scraper_job.subscribe()
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        self.write_event("status", scraper_job.snapshot())

        try:
            while True:
                try:
                    message = subscriber.get(timeout=2)
                    self.write_event(message["event"], message["payload"])
                except queue.Empty:
                    self.write_event("heartbeat", scraper_job.snapshot())
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            scraper_job.unsubscribe(subscriber)

    def write_event(self, event, payload):
        data = json.dumps(payload, ensure_ascii=False)
        self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode("utf-8"))
        self.wfile.flush()


def run(host="127.0.0.1", port=8765):
    server = ThreadingHTTPServer((host, port), DashboardHandler)
    print(f"CS2 dashboard running at http://{host}:{port}")
    print("Press Ctrl+C to stop.")
    server.serve_forever()


def main():
    port = 8765
    host = "127.0.0.1"
    if len(sys.argv) > 1:
        port = int(sys.argv[1])
    run(host=host, port=port)


if __name__ == "__main__":
    main()
