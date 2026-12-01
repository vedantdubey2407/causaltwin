"""In-memory sessions and background jobs.

A session holds one generated dataset. The engine-side objects (observational dataset, discovered graph,
fitted SCM, bootstrap refits) and the ground truth are kept in separate fields; routers only touch
`truth` in endpoints whose responses label the result as ground truth.
"""
from __future__ import annotations

import logging
import threading
import time
import traceback
import uuid
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable

from causaltwin.common.spec import ObservationalDataset
from causaltwin.engine.graph_model import CausalGraph
from causaltwin.engine.scm import FittedSCM

log = logging.getLogger(__name__)


class NotFound(Exception):
    pass


class BadRequest(Exception):
    pass


@dataclass
class Session:
    id: str
    scenario: str
    seed: int
    n_steps: int
    dataset: ObservationalDataset      # what the engine may see
    truth: Any                         # GroundTruth: evaluation / labelled overlays only
    created: float = field(default_factory=time.time)
    graph: CausalGraph | None = None
    graph_params: dict | None = None
    scm: FittedSCM | None = None
    boots: list[FittedSCM] | None = None
    fit_data: ObservationalDataset | None = None   # data the model is fitted on (full history or post-change)
    adapted: bool = False
    dynamic: dict | None = None
    lock: threading.RLock = field(default_factory=threading.RLock)

    @property
    def model_data(self) -> ObservationalDataset:
        return self.fit_data if self.fit_data is not None else self.dataset

    def require_model(self) -> FittedSCM:
        if self.scm is None:
            raise BadRequest("Run causal discovery for this dataset first (POST /api/causal/discover).")
        return self.scm

    def bootstraps(self, n_boot: int = 10) -> list[FittedSCM]:
        with self.lock:
            scm = self.require_model()
            if self.boots is None or len(self.boots) < n_boot:
                self.boots = scm.bootstrap(self.model_data, n_boot, seed=self.seed + 1000)
            return self.boots[:n_boot]


class Store:
    def __init__(self, max_sessions: int = 4):
        self._s: OrderedDict[str, Session] = OrderedDict()
        self._lock = threading.Lock()
        self.max_sessions = max_sessions

    def add(self, session: Session) -> Session:
        with self._lock:
            self._s[session.id] = session
            while len(self._s) > self.max_sessions:
                old, _ = self._s.popitem(last=False)
                log.info("evicted session %s", old)
        return session

    def get(self, sid: str | None) -> Session:
        with self._lock:
            if sid is None:
                if not self._s:
                    raise NotFound("No dataset yet. Generate one with POST /api/simulator/generate.")
                return next(reversed(self._s.values()))
            if sid not in self._s:
                raise NotFound(f"Unknown dataset_id '{sid}'.")
            self._s.move_to_end(sid)
            return self._s[sid]

    def list(self) -> list[Session]:
        with self._lock:
            return list(self._s.values())


@dataclass
class Job:
    id: str
    kind: str
    status: str = "queued"            # queued | running | done | error
    result: Any = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None


class Jobs:
    def __init__(self, workers: int = 1):
        self._pool = ThreadPoolExecutor(max_workers=workers)
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()

    def submit(self, kind: str, fn: Callable[[], Any]) -> Job:
        job = Job(uuid.uuid4().hex[:12], kind)
        with self._lock:
            self._jobs[job.id] = job

        def run():
            job.status = "running"
            try:
                job.result = fn()
                job.status = "done"
            except Exception as e:  # noqa: BLE001 - reported to the client
                job.status, job.error = "error", f"{type(e).__name__}: {e}"
                log.error("job %s failed: %s", job.id, traceback.format_exc())
            job.finished = time.time()

        self._pool.submit(run)
        return job

    def get(self, jid: str) -> Job:
        with self._lock:
            if jid not in self._jobs:
                raise NotFound(f"Unknown job_id '{jid}'.")
            return self._jobs[jid]


STORE = Store()
JOBS = Jobs()


def new_id() -> str:
    return uuid.uuid4().hex[:10]
