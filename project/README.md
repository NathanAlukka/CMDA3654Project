# Analysis source and supporting files

See the [root README](../README.md) for the project explanation, version notice, complete setup instructions, methods, configuration, and expected results.

From the repository root:

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r project/requirements-lock.txt
python -m unittest discover -s project -v
python project/run_analysis.py
```

Run `run_analysis.py` as the entry point. The saved CSV makes the analysis independent of a fresh market-data download. The notebook is optional. `ref.py` is the separate original oil-futures reference and is not part of the runnable MA/V workflow.

This source still contains the earlier fixed/rolling, stop-4, 60-interval implementation. It does not yet include the team's subsequently specified fixed-only, stop-3.5 revision with a 2021–November 2026 test period. See the root README before interpreting or submitting the archive.
