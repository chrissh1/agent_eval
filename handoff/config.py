"""Shared experiment settings.

The length caps apply only to the written and structured summaries. They are
output-token budgets measured with the cl100k tokenizer, which is an estimate
for Gemini rather than the provider's own tokenizer.
"""

from pathlib import Path

from dotenv import load_dotenv

# The Gemini key lives in the τ-bench checkout. Do not override a key already set.
load_dotenv(Path(__file__).resolve().parents[1] / "tau2-bench" / ".env")

DOMAIN = "retail"
TASK_SPLIT = "base"
DEFAULT_MODEL = "gemini/gemini-3.8-flash"
DEFAULT_LLM_ARGS = {"temperature": 0}
DEFAULT_MAX_STEPS = 200
DEFAULT_SEED = 0

# Two caps for the summary handoffs. Full conversation is not capped.
LENGTH_LIMITS = {
    "short": 120,
    "long": 400,
}

DEV_TASKS = 10
EVAL_TASKS = 40
# The proposal's running example stays in the development set.
PINNED_DEV_TASKS = ("0",)

PACKAGE_ROOT = Path(__file__).resolve().parent
DATA_DIR = PACKAGE_ROOT / "data"
RUNS_DIR = PACKAGE_ROOT / "runs"
TASKS_PATH = DATA_DIR / "tasks.json"
ANNOTATION_PATH = DATA_DIR / "annotation_sheet.json"
