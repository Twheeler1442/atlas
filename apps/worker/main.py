"""Worker process entry point: ``python -m apps.worker.main [--run RUN] [--until-idle]``.

Training runs here, outside the API process, so the API and cancel commands stay responsive."""

from __future__ import annotations

import argparse
import logging
import os
import time

from atlas.experiment_engine.worker import Worker
from atlas.service import Atlas


def main() -> None:
    p = argparse.ArgumentParser(description="ATLAS worker")
    p.add_argument("--run", help="only process tasks of this run")
    p.add_argument("--until-idle", action="store_true", help="exit when no task is ready")
    p.add_argument("--poll", type=float, default=1.0)
    args = p.parse_args()
    logging.basicConfig(
        level=os.environ.get("ATLAS_LOG_LEVEL", "INFO"),
        format="%(asctime)s %(name)s %(levelname)s %(message)s",
    )
    worker = Worker(Atlas())
    if args.until_idle:
        n = worker.run_until_idle(args.run)
        logging.getLogger("atlas.worker").info("idle after %d tasks", n)
        return
    while True:
        if not worker.run_once(args.run):
            time.sleep(args.poll)


if __name__ == "__main__":
    main()
