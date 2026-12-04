"""CPU check on committed files: analysis/post_numbers.py runs on results/ and analysis/out/, its
output is the AUTO:post block of docs/results.md as committed, and the post's headline numbers are
in it."""
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_post_numbers_match_results_md():
  out = subprocess.run([sys.executable, "analysis/post_numbers.py"], cwd=ROOT, check=True,
                       capture_output=True, text=True).stdout.strip()
  txt = (ROOT / "docs" / "results.md").read_text()
  block = re.search(r"<!-- AUTO:post -->\n(.*?)\n<!-- /AUTO:post -->", txt, re.S).group(1).strip()
  assert out == block, "docs/results.md is stale: run python3 analysis/post_numbers.py --write"
  for n in ("51.94", "27.58", "13.44", "14.07", "14.43", "0.0016", "78.0", "23.0", "83.0",
            "28.1 [21.1, 36.5]", "91.4 [85.3, 95.1]", "306 s"):
    assert n in block, n
