"""Offline one-cycle benchmark: python -m tests.benchmark_main [--revision HASH].

Only ReplayDevice and fake_llm are used. Historical main/config are read with
git show without modifying the checkout; output is written under debug_out/.
"""

import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import types

from executor import Executor
from strategy import LLMStrategy
from tests.replay import DEFAULT_FIXTURE_DIR, ReplayDevice, fake_llm
from vision import Vision


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision")
    args = parser.parse_args()
    if args.revision:
        for name, filename in (("app_config", "app_config.py"), ("benchmark_app", "main.py")):
            source = subprocess.check_output(["git", "show", f"{args.revision}:{filename}"], text=True)
            module = types.ModuleType(name)
            module.__file__ = str(Path(filename).resolve())
            sys.modules[name] = module
            exec(compile(source, filename, "exec"), module.__dict__)
        app = sys.modules["benchmark_app"]
    else:
        import main as app
    app.config.MIN_GOLD = app.config.MIN_ELIXIR = 0
    output = Path("debug_out") / f"timing_{args.revision or 'after'}"
    device = ReplayDevice(sorted(DEFAULT_FIXTURE_DIR.glob("*.png"))[0])
    executor = Executor(output)
    execute = executor.execute
    measured = {}

    def measured_execute(*a, **kw):
        measured["time_to_first_action"] = time.perf_counter() - started
        return execute(*a, **kw)

    executor.execute = measured_execute

    def forbidden_factory(timeout_s):
        raise AssertionError("No live LLM permitted")

    planner = LLMStrategy(llm=fake_llm, total_timeout_s=3, llm_factory=forbidden_factory)
    vision = Vision()
    started = time.perf_counter()
    result = app.run_once(device, vision, planner, executor, debug_out=output)
    summary = json.loads(result.summary_path.read_text())
    print(json.dumps({"revision": args.revision or "after", "timing": summary["timing"],
                      "measured": measured, "summary": str(result.summary_path)}, indent=2))


if __name__ == "__main__":
    main()
