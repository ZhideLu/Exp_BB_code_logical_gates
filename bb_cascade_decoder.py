"""Copy of Exp_memory/cascade_decoder.py (identical code) under its own module name, so that the
scripts of Exp_memory, which import from this folder as well, cannot pick up the wrong copy. Used
by the decoding of the gate experiments (exp_pipeline.py).

Two-stage decoder for the BB-code experiment:

  stage 1  Relay-BP (relay_bp.RelayDecoderF32, parameters: RelayConfig). Batches of shots are
           decoded in parallel threads (relay_bp, parallel=True; the thread count can be
           limited with the environment variable RAYON_NUM_THREADS);
  stage 2  for every shot on which Relay-BP did not converge (no error estimate
           reproducing the syndrome), an exact minimum-weight decoder solved as
           a mixed-integer program with python-mip (CBC), in a process pool:

               minimize   sum_j w_j e_j,         w_j = log((1 - p_j) / p_j)
               subject to sum_j H_ij e_j - 2 k_i = s_i   for every detector i
                          e_j in {0,1},  k_i integer >= 0

           i.e. the most likely error mechanism set consistent with the
           syndrome, solved to proven optimality within MipConfig.time_limit
           (default 300 s per shot). A solve stopped by the limit returns the
           best feasible solution found so far (status FEASIBLE), or nothing
           if it has none (NO_SOLUTION_FOUND; the caller keeps the Relay-BP
           guess). Predicted logical flips are L . e (mod 2).

The MIP stage can be deferred: decode all shots with Relay-BP first, then send all
non-converged shots to the MIP pool (relay_stage + mip_stage). CascadeDecoder.decode does both
for one batch.
"""

from __future__ import annotations

import sys
import time
from dataclasses import asdict, dataclass
from multiprocessing import get_context

import numpy as np
from scipy import sparse


@dataclass(frozen=True)
class RelayConfig:
    """Relay-BP parameters; the defaults are used for the experimental data."""
    gamma0: float = 0.1            # uniform memory weight for the first ensemble
    pre_iter: int = 100            # max BP iterations for the first ensemble
    num_sets: int = 100            # number of relay ensemble elements
    set_max_iter: int = 100        # max BP iterations per relay ensemble element
    gamma_dist_min: float = -0.24  # range of the disordered memory weights
    gamma_dist_max: float = 0.6
    stop_nconv: int = 50           # number of relay solutions to find before stopping

    def kwargs(self):
        return dict(gamma0=self.gamma0, pre_iter=self.pre_iter, num_sets=self.num_sets,
                    set_max_iter=self.set_max_iter,
                    gamma_dist_interval=(self.gamma_dist_min, self.gamma_dist_max),
                    stop_nconv=self.stop_nconv)

    def to_dict(self):
        return asdict(self)


DEFAULT_MIP_TIME_LIMIT = 300.0                            # seconds per MIP solve
TIME_LIMIT_STATUSES = ("FEASIBLE", "NO_SOLUTION_FOUND")   # MIP solve stopped by the time limit


@dataclass(frozen=True)
class MipConfig:
    """MIP fallback settings."""
    enabled: bool = True
    time_limit: float = DEFAULT_MIP_TIME_LIMIT   # seconds per shot (then the best feasible solution); 0 = no limit
    threads: int = 1          # CBC threads per solve
    workers: int = 1          # processes for the MIP shots

    def to_dict(self):
        return asdict(self)


@dataclass
class CascadeResult:
    observables: np.ndarray        # (n, k) predicted logical flips
    relay_converged: np.ndarray    # (n,) Relay-BP found a syndrome-consistent solution
    mip_attempted: np.ndarray      # (n,) shot was sent to the MIP fallback
    mip_success: np.ndarray        # (n,) MIP returned a syndrome-consistent solution
    relay_iterations: np.ndarray   # (n,)
    relay_seconds: float = 0.0
    mip_seconds: float = 0.0
    mip_timeout: np.ndarray | None = None   # (n,) MIP solve stopped by the time limit


# MIP (exact minimum-weight) decoding
def mip_decode(check_matrix, observables_matrix, error_priors, syndrome, time_limit=DEFAULT_MIP_TIME_LIMIT,
               threads=1):
    """Decode one syndrome in at most time_limit seconds (0 = no limit). Returns (predicted observables or
    None, status name): OPTIMAL, or at the time limit FEASIBLE (the best feasible solution found) or
    NO_SOLUTION_FOUND (None)."""
    from mip import BINARY, CBC, INTEGER, MINIMIZE, Model, OptimizationStatus, xsum

    h = sparse.csr_matrix(check_matrix)
    syndrome = np.asarray(syndrome, dtype=np.int64).reshape(-1) % 2
    num_dets, num_faults = h.shape
    priors = np.clip(np.asarray(error_priors, dtype=np.float64), 1e-15, 1 - 1e-15)
    weights = np.maximum(np.log((1 - priors) / priors), 0.0)

    model = Model(sense=MINIMIZE, solver_name=CBC)
    model.verbose = 0
    model.threads = int(threads)
    model.max_mip_gap = 0.0       # solve to proven optimality (python-mip default: 1e-4 relative gap)
    model.max_mip_gap_abs = 1e-9
    e = [model.add_var(var_type=BINARY) for _ in range(num_faults)]
    for i in range(num_dets):
        cols = h.indices[h.indptr[i]:h.indptr[i + 1]]
        k = model.add_var(var_type=INTEGER, lb=0, ub=max(len(cols) // 2, 1))
        model += xsum(e[int(j)] for j in cols) - 2 * k == int(syndrome[i])
    model.objective = xsum(float(weights[j]) * e[j] for j in range(num_faults))
    status = model.optimize(max_seconds=float(time_limit)) if time_limit > 0 else model.optimize()
    if status not in (OptimizationStatus.OPTIMAL, OptimizationStatus.FEASIBLE):
        return None, status.name

    est = np.array([round(v.x or 0.0) for v in e], dtype=np.int64) % 2
    if not np.array_equal(np.asarray(h @ est).ravel() % 2, syndrome):
        return None, "solution does not reproduce the syndrome"
    obs = np.asarray(sparse.csr_matrix(observables_matrix) @ est).ravel() % 2
    return obs.astype(np.uint8), status.name


_WORKER = {}


def _mip_worker_init(check_matrix, observables_matrix, error_priors, time_limit, threads):
    _WORKER.update(h=check_matrix, l=observables_matrix, p=error_priors, t=time_limit, th=threads)


def _mip_worker(item):
    idx, syndrome = item
    t0 = time.time()
    obs, status = mip_decode(_WORKER["h"], _WORKER["l"], _WORKER["p"], syndrome, _WORKER["t"], _WORKER["th"])
    return idx, obs, status, time.time() - t0


def _pool_context():
    # fork on Linux, spawn elsewhere (macOS / Windows)
    return get_context("fork" if sys.platform.startswith("linux") else "spawn")


def mip_decode_many(check_matrix, observables_matrix, error_priors, syndromes, indices,
                    workers=1, time_limit=DEFAULT_MIP_TIME_LIMIT, threads=1):
    """Decode syndromes[i] for i in indices; workers > 1 uses a process pool.
    Yields (index, observables or None, status, seconds) as results arrive."""
    items = [(int(i), np.asarray(syndromes[i], dtype=np.uint8)) for i in indices]
    if not items:
        return
    h = sparse.csr_matrix(check_matrix)
    l = sparse.csr_matrix(observables_matrix)
    p = np.asarray(error_priors, dtype=np.float64)
    if workers > 1 and len(items) > 1:
        with _pool_context().Pool(min(workers, len(items)), initializer=_mip_worker_init,
                                  initargs=(h, l, p, time_limit, threads)) as pool:
            yield from pool.imap_unordered(_mip_worker, items, chunksize=1)
    else:
        _mip_worker_init(h, l, p, time_limit, threads)
        for item in items:
            yield _mip_worker(item)


# Cascade
class CascadeDecoder:
    def __init__(self, check_matrix, observables_matrix, error_priors,
                 relay=RelayConfig(), mip=MipConfig()):
        import relay_bp

        self.check_matrix = sparse.csr_matrix(check_matrix)
        self.observables_matrix = sparse.csr_matrix(observables_matrix)
        self.error_priors = np.asarray(error_priors, dtype=np.float64)
        self.mip_config = mip
        decoder = relay_bp.RelayDecoderF32(check_matrix, error_priors=self.error_priors, **relay.kwargs())
        self.runner = relay_bp.ObservableDecoderRunner(decoder, observables_matrix)

    def relay_stage(self, detectors):
        """Relay-BP on a batch (parallel threads). Returns (observables, converged, iterations, seconds)."""
        det = np.ascontiguousarray(np.asarray(detectors, dtype=np.uint8))
        t0 = time.time()
        results = self.runner.decode_observables_detailed_batch(det, parallel=True, progress_bar=False)
        seconds = time.time() - t0
        obs = np.array([np.asarray(r.observables, dtype=np.uint8) for r in results]).reshape(det.shape[0], -1)
        converged = np.array([bool(r.converged) for r in results], dtype=bool)
        iterations = np.array([int(r.iterations) for r in results], dtype=np.int64)
        return obs, converged, iterations, seconds

    def mip_stage(self, detectors, indices):
        """MIP decoding of detectors[i] for i in indices (process pool if workers > 1), at most
        MipConfig.time_limit seconds per shot. Yields (index, observables or None, status, seconds)."""
        cfg = self.mip_config
        yield from mip_decode_many(self.check_matrix, self.observables_matrix, self.error_priors,
                                   detectors, indices, cfg.workers, cfg.time_limit, cfg.threads)

    def decode(self, detectors):
        """Relay-BP on the batch, then MIP on its non-converged shots."""
        det = np.ascontiguousarray(np.asarray(detectors, dtype=np.uint8))
        n = det.shape[0]
        obs, converged, iterations, relay_seconds = self.relay_stage(det)
        attempted = np.zeros(n, dtype=bool)
        success = np.zeros(n, dtype=bool)
        timeout = np.zeros(n, dtype=bool)
        t1 = time.time()
        todo = np.flatnonzero(~converged) if self.mip_config.enabled else []
        for i, o, st, _ in self.mip_stage(det, todo):
            attempted[i] = True
            timeout[i] = st in TIME_LIMIT_STATUSES
            if o is not None:             # keep the Relay-BP guess if the MIP failed
                obs[i] = o
                success[i] = True
        return CascadeResult(obs, converged, attempted, success, iterations, relay_seconds, time.time() - t1,
                             timeout)
