"""Keep the user's local .env (real API key, voice devices, ...) out of the test run."""
import os

os.environ.setdefault("VRC_AI_ENV_FILE", os.path.join(os.path.dirname(__file__), "_no_such.env"))
