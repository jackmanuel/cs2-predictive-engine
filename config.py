"""
Central configuration for the CS2 Predictive Engine.
Loads environment variables and defines paths, API settings, and hyperparameters.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# --- Paths ---
PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
HLTV_MATCHES_DB = RAW_DIR / "hltv_matches.db"
HLTV_MATCHES_FILE = RAW_DIR / "hltv_matches.json"
PROCESSED_DIR = DATA_DIR / "processed"
CHECKPOINT_DIR = DATA_DIR / "checkpoints"

# Create directories on import
for d in [RAW_DIR, PROCESSED_DIR, CHECKPOINT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# --- Feature Engineering ---
MIN_MATCHES_THRESHOLD = 1   # Only include teams with at least this many matches
DEFAULT_TEAM_RANK = 750     # Fallback for unranked or new teams

# Rolling window periods (days) for temporal features
FORM_WINDOW_DAYS_LONG = 90  # Long-term macro form
FORM_WINDOW_DAYS = 30       # General win rate, dominance, resilience, SoS, comfort
FORM_WINDOW_DAYS_SHORT = 7  # Short-term momentum
MAP_WINDOW_DAYS = 90        # Map-specific win rate (needs wider window for sample size)
H2H_WINDOW_DAYS = 30        # Recent head-to-head map counts
VETO_WINDOW_DAYS = 90       # Veto sim historical stats window

DEFAULT_SOS_RANK = 100      # Fallback opponent rank for SoS when no history exists

# --- Monte Carlo Simulation ---
MC_ITERATIONS = 10000       # Default iterations for veto simulation
MC_THRESHOLD = 0.90         # Cumulative probability cutoff for path selection
SWISS_VETO_ITERATIONS = 1000
SWISS_STAGE_ITERATIONS = 10000

# Probability that the higher-seeded team chooses Team B (letting the lower seed
# start the veto) in Valve Major Swiss matches. Recalibrate from scraped Major
# data with: python scripts/analyze_major_veto_order.py
SWISS_LOWER_SEED_STARTS_VETO_PROB = {
    "bo1": 0.90,
    "bo3": 0.87,
}

# --- Model Hyperparameters ---
LEARNING_RATE = 1e-3
BATCH_SIZE = 32
EPOCHS = 100
EARLY_STOPPING_PATIENCE = 10
DROPOUT_RATE = 0.3

# Train/Val/Test split ratios (temporal, not random)
TRAIN_RATIO = 0.7
VAL_RATIO = 0.15
TEST_RATIO = 0.15
