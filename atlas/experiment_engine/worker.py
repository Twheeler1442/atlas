"""Worker loop: recover expired leases, lease one ready task, run it with a heartbeat, record the outcome."""

from __future__ import annotations

import logging
import os
import socket
import threading
import time
import traceback
from typing import TYPE_CHECKING

from atlas.contracts import TaskKind
from atlas.coordinator.queue import LeaseLost

from .handlers import HANDLERS, NON_RETRYABLE, TaskFailure

if TYPE_CHECKING:
    from atlas.service import Atlas

log = logging.getLogger("atlas.worker")


class Worker:
    def __init__(self, atlas: Atlas, worker_id: str | None = None):
        self.atlas = atlas
        self.worker_id = worker_id or f"worker-{socket.gethostname()}-{os.getpid()}"

    def _heartbeat(self, task_id: str, stop: threading.Event) -> None:
        interval = max(self.atlas.queue.lease_seconds / 3, 0.2)
        while not stop.wait(interval):
            if not self.atlas.queue.heartbeat(task_id, self.worker_id):
                return

    def run_once(self, run_id: str | None = None) -> bool:
        self.atlas.queue.recover_expired()
        task = self.atlas.queue.lease(self.worker_id, run_id=run_id)
        if task is None:
            return False
        self.atlas.queue.start(task, self.worker_id)
        stop = threading.Event()
        hb = threading.Thread(target=self._heartbeat, args=(task["id"], stop), daemon=True)
        hb.start()
        try:
            HANDLERS[TaskKind(task["kind"])](self.atlas, task, self.worker_id)
            log.info("task %s succeeded", task["name"])
        except LeaseLost as exc:
            log.warning("task %s: lease lost, result discarded (%s)", task["name"], exc)
        except NON_RETRYABLE as exc:
            retryable = isinstance(exc, TaskFailure) and exc.retryable
            self.atlas.queue.fail(task, self.worker_id, f"{type(exc).__name__}: {exc}", retryable=retryable)
            log.warning("task %s failed: %s", task["name"], exc)
        except Exception as exc:  # unexpected: bounded retry
            detail = "".join(traceback.format_exception_only(type(exc), exc)).strip()
            self.atlas.queue.fail(task, self.worker_id, detail, retryable=True)
            log.exception("task %s raised", task["name"])
        finally:
            stop.set()
            hb.join(timeout=5)
        return True

    def run_until_idle(self, run_id: str | None = None, max_seconds: float = 3600) -> int:
        """Process tasks until nothing is ready. Returns the number of tasks handled."""
        deadline = time.monotonic() + max_seconds
        handled = 0
        while time.monotonic() < deadline:
            if self.run_once(run_id):
                handled += 1
                continue
            if not self._has_pending(run_id):
                break
            time.sleep(0.2)  # tasks still leased elsewhere or waiting on an expired lease
        return handled

    def _has_pending(self, run_id: str | None) -> bool:
        sql = """SELECT COUNT(*) AS n FROM tasks t JOIN runs r ON r.id = t.run_id
                 WHERE t.state IN ('queued','leased','running')
                   AND r.state IN ('running','evaluating','final_test')"""
        params: tuple = ()
        if run_id:
            sql += " AND t.run_id = ?"
            params = (run_id,)
        return self.atlas.db.one(sql, params)["n"] > 0
