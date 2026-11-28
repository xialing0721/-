"""Keep the user's local .env (real API key, voice devices, ...) out of the test run.
Existing tests describe the plain "I am an AI" mode; human mode has its own tests that turn it on explicitly."""
import os

os.environ.setdefault("VRC_AI_ENV_FILE", os.path.join(os.path.dirname(__file__), "_no_such.env"))
os.environ.setdefault("VRC_AI_HUMAN", "0")
os.environ.setdefault("VRC_EVAL_LOG_DIR", "")
