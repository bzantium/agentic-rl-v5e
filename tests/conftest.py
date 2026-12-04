# pyproject.toml points pytest's --basetemp at .cache/pytest; a fresh clone has no .cache/ yet.
import importlib.util
from pathlib import Path

Path(__file__).resolve().parent.parent.joinpath(".cache").mkdir(exist_ok=True)

# These tests need the runtime's JAX + Tunix stack (bootstrap_runtime.sh), not the laptop venv.
# Without JAX they are skipped, so a plain `pytest` on a laptop runs only the CPU checks.
if importlib.util.find_spec("jax") is None:
  collect_ignore = ["fp32_master_test.py", "host_timing_test.py", "remat_config_test.py",
                    "resume_test.py", "stop_rule_test.py", "test_split_step_cpu.py"]
