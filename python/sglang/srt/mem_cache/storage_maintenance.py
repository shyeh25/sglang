"""Background maintenance of pages in the HiCache storage tier (L3).

``StorageMaintenance`` removes or touches stored pages off the scheduler
thread: one daemon thread per cache drains a bounded queue and calls the
backend's ``batch_remove_v2`` / ``batch_touch_v2``. A full queue drops the
operation and counts it; a dropped removal leaves the pages to the backend's
own eviction, and a dropped touch leaves their lease as it was, so neither
changes what a lookup returns beyond a later miss.

A removal is never forced: a page a reader holds (e.g. under a Mooncake read
lease, which a touch grants too) stays, so a read in progress is never cut
short. The worker removes such a page again after RETRY_DELAYS_S and, once
they run out, leaves it to the backend's own eviction. A page written to
storage again is left out of every removal decided before (cancel_removals),
and its write waits for a removal call still running for it
(wait_for_removals, on the writer's thread).

``StorageTouchOnHit`` (SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL) touches the
stored copy of a prefix the device tier serves. A device hit never reaches storage,
so a backend that evicts by last access (Mooncake leases) would otherwise age
a live prefix's stored copy like dead data and evict it first once its pool
is full. Each tree node is touched at most once per interval.

Decisions read only tree state and the clock; the touch is per rank (every
rank touches its own rank-suffixed objects), so ranks need not agree on it.
"""

from __future__ import annotations

import heapq
import logging
import queue
import threading
import time
from collections import OrderedDict
from typing import TYPE_CHECKING, Callable, Iterable, Optional

from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer

if TYPE_CHECKING:
    from sglang.srt.mem_cache.hicache_storage import HiCacheStorage
    from sglang.srt.mem_cache.unified_cache.swa_storage_retention import (
        RemovedWindowPages,
    )
    from sglang.srt.mem_cache.unified_cache.unified_tree_core_interface import (
        NodeId,
    )
    from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

logger = logging.getLogger(__name__)


def _pool_name(pool) -> str:
    # Pools arrive as PoolName or as their plain name.
    return pool.value if isinstance(pool, PoolName) else pool


REMOVE = "remove"
TOUCH = "touch"


class StorageMaintenance:
    """Asynchronous page removal and touch against the attached storage backend."""

    QUEUE_LIMIT = 4096
    # Same bound as the stop of the HiCache storage workers.
    PAUSE_TIMEOUT_S = 60.0
    LOG_INTERVAL_S = 60.0
    # Delays before removing a held page again; Mooncake's default read lease
    # is 10 s.
    RETRY_DELAYS_S = (10.0, 20.0, 40.0)
    # How often a storage write still waiting on a removal call warns.
    WRITE_WAIT_LOG_S = 60.0

    def __init__(
        self,
        backend_fn: Callable[[], Optional[HiCacheStorage]],
        *,
        synchronous: bool = False,
        clock: Callable[[], float] = time.monotonic,
    ):
        # The backend is resolved per operation: storage can be attached and
        # detached at runtime.
        self._backend_fn = backend_fn
        self._synchronous = synchronous
        self._clock = clock
        self._queue: queue.Queue = queue.Queue(maxsize=self.QUEUE_LIMIT)
        self._thread: Optional[threading.Thread] = None
        self._thread_lock = threading.Lock()
        # Held while an operation runs, so pause() can wait for it; an operation
        # queued before the last pause() is skipped.
        self._apply_lock = threading.Lock()
        self._generation = 0
        # Held removals as (due, seq, pool, pages, attempt, token): the worker
        # uses them under _apply_lock, a synchronous caller directly. One whose
        # removal decision was dropped or cancelled since removes nothing.
        self._retries: list = []
        self._retry_seq = 0
        # Under _fence: (pool, page) -> token of the removal decided for it,
        # until it is removed, given up or written again; and the pages a
        # removal call is running for.
        self._fence = threading.Condition()
        self._removing: dict[tuple[str, str], int] = {}
        self._removing_now: set[tuple[str, str]] = set()
        self._token = 0
        self._paused = False
        self._warned: set[str] = set()
        self._last_log = time.monotonic()
        self.stats = {
            "remove_ops": 0,
            "remove_pages": 0,
            "remove_misses": 0,
            "remove_held": 0,
            "remove_abandoned": 0,
            "touch_ops": 0,
            "touch_pages": 0,
            "touch_misses": 0,
            "dropped": 0,
            "errors": 0,
        }
        # (op, pool) -> [ops, submitted pages, misses]
        self.pool_stats: dict[tuple[str, str], list[int]] = {}

    def supports(self, op: str) -> bool:
        """Whether the attached backend can run ``op``; warns once when not."""
        backend = self._backend_fn()
        if backend is None:
            return False
        supported = (
            backend.supports_batch_remove()
            if op == REMOVE
            else backend.supports_batch_touch()
        )
        if not supported and op not in self._warned:
            self._warned.add(op)
            logger.warning(
                "HiCache storage backend %s cannot %s pages; skipping it.",
                type(backend).__name__,
                op,
            )
        return supported

    def remove(self, pool: PoolName, page_hashes: Iterable[str]) -> None:
        self._submit(REMOVE, pool, page_hashes)

    def touch(self, pool: PoolName, page_hashes: Iterable[str]) -> None:
        self._submit(TOUCH, pool, page_hashes)

    def _submit(self, op: str, pool: PoolName, page_hashes: Iterable[str]) -> None:
        pages = list(page_hashes)
        if not pages or self._paused or not self.supports(op):
            return
        token = self._decide_removal(pool, pages) if op == REMOVE else 0
        if self._synchronous:
            self._apply(op, pool, pages, self._generation, token)
            return
        self._ensure_thread()
        try:
            self._queue.put_nowait((self._generation, op, pool, pages, token))
        except queue.Full:
            self.stats["dropped"] += 1
            if op == REMOVE:
                self._forget(pool, pages, token)

    def _ensure_thread(self) -> None:
        if self._thread is not None:
            return
        with self._thread_lock:
            if self._thread is None:
                self._thread = threading.Thread(
                    target=self._run, name="hicache-storage-maintenance", daemon=True
                )
                self._thread.start()

    def _run(self) -> None:
        while True:
            try:
                item = self._queue.get(timeout=self._retry_wait())
            except queue.Empty:
                item = None
            with self._apply_lock:
                if item is not None:
                    generation, op, pool, pages, token = item
                    if generation == self._generation:
                        self._apply(op, pool, pages, generation, token)
                self.run_due_retries()
            self._maybe_log()

    def _retry_wait(self) -> Optional[float]:
        with self._apply_lock:
            if not self._retries:
                return None
            return max(0.0, self._retries[0][0] - self._clock())

    def run_due_retries(self) -> None:
        """Remove again the held pages whose delay is over (the worker calls
        this; with ``synchronous`` the caller does)."""
        now = self._clock()
        while self._retries and self._retries[0][0] <= now:
            _, _, pool, pages, attempt, token = heapq.heappop(self._retries)
            self._apply(REMOVE, pool, pages, self._generation, token, attempt)

    def pause(self) -> bool:
        """Before the backend is closed or replaced: stop taking operations,
        then drop_pending()."""
        self._paused = True
        return self.drop_pending()

    def drop_pending(self) -> bool:
        """Drop the queued operations and held removals, and wait for the
        running one. False when it is still running after PAUSE_TIMEOUT_S."""
        self._generation += 1
        with self._fence:
            self._removing.clear()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if not self._apply_lock.acquire(timeout=self.PAUSE_TIMEOUT_S):
            logger.warning(
                "HiCache storage maintenance: a backend call is still running "
                "after %.0f s",
                self.PAUSE_TIMEOUT_S,
            )
            return False
        self._retries.clear()
        self._apply_lock.release()
        return True

    def resume(self) -> None:
        self._paused = False

    def cancel_removals(self, pool: PoolName, page_hashes: Iterable[str]) -> None:
        """``page_hashes`` of ``pool`` are staged to be written to storage
        again: drop the removals decided for them before, queued or held. A
        removal call already running for them is waited out by the write
        (wait_for_removals)."""
        name = _pool_name(pool)
        with self._fence:
            if self._removing:
                for page in page_hashes:
                    self._removing.pop((name, page), None)

    def wait_for_removals(
        self,
        pool_pages: Iterable[tuple[PoolName, Iterable[str]]],
        stopping: Callable[[], bool] = lambda: False,
    ) -> None:
        """On the storage writer's thread, before it writes these pages: wait
        until no removal call runs for any of them, so a removal decided
        before the write was staged never lands after it. Returns early once
        ``stopping()`` (the write is then skipped too)."""
        with self._fence:
            if not self._removing_now:
                return
            keys = {
                (_pool_name(pool), page) for pool, pages in pool_pages for page in pages
            }
            started = time.monotonic()
            next_log = self.WRITE_WAIT_LOG_S
            while not self._removing_now.isdisjoint(keys) and not stopping():
                self._fence.wait(1.0)
                waited = time.monotonic() - started
                if waited >= next_log:
                    next_log += self.WRITE_WAIT_LOG_S
                    logger.warning(
                        "HiCache storage write has waited %.0f s for a removal "
                        "of its pages",
                        waited,
                    )

    def _decide_removal(self, pool: PoolName, pages: list[str]) -> int:
        """Register a removal of ``pages``; a page that already has one
        keeps it."""
        name = _pool_name(pool)
        with self._fence:
            self._token += 1
            for page in pages:
                self._removing.setdefault((name, page), self._token)
            return self._token

    def _forget(self, pool: PoolName, pages: list[str], token: int) -> None:
        """A removal that never ran: drop what it registered."""
        name = _pool_name(pool)
        with self._fence:
            for page in pages:
                if self._removing.get((name, page)) == token:
                    del self._removing[(name, page)]

    def _claim(self, pool: PoolName, pages: list[str], token: int) -> list[str]:
        """The pages whose removal ``token`` still stands, marked running."""
        name = _pool_name(pool)
        with self._fence:
            mine = [p for p in pages if self._removing.get((name, p)) == token]
            self._removing_now.update((name, p) for p in mine)
        return mine

    def _settle(
        self, pool: PoolName, pages: list[str], token: int, keep: Iterable[str] = ()
    ) -> None:
        """The removal call for ``pages`` is over; all but ``keep`` (to be
        removed again) are done."""
        name = _pool_name(pool)
        keep = set(keep)
        with self._fence:
            for page in pages:
                key = (name, page)
                self._removing_now.discard(key)
                if page not in keep and self._removing.get(key) == token:
                    del self._removing[key]
            self._fence.notify_all()

    def _apply(
        self,
        op: str,
        pool: PoolName,
        pages: list[str],
        generation: int,
        token: int = 0,
        attempt: int = 0,
    ) -> None:
        backend = self._backend_fn()
        if op == REMOVE:
            pages = self._claim(pool, pages, token)
        if backend is None or not pages:
            if op == REMOVE:
                self._settle(pool, pages, token)
            return
        if pool == PoolName.KV:
            transfers, include_kv = None, True
        else:
            transfers, include_kv = [PoolTransfer(name=pool)], False
        try:
            if op == TOUCH:
                misses = backend.batch_touch_v2(pages, transfers, include_kv=include_kv)
            else:
                result = backend.batch_remove_v2(
                    pages, transfers, include_kv=include_kv
                )
        except Exception:  # a lost removal or touch only costs retention
            self.stats["errors"] += 1
            logger.exception("HiCache storage %s of pool %s failed", op, pool)
            if op == REMOVE:
                self._settle(pool, pages, token)
            return
        if op == TOUCH:
            self._count(TOUCH, pool, 1, len(pages), int(misses))
            return
        # A retry counts its misses, not another op or its pages again.
        first = attempt == 0
        self._count(REMOVE, pool, int(first), len(pages) if first else 0, result.misses)
        held = result.held
        if held and not self._hold(pool, held, attempt, generation, token):
            held = []
        self._settle(pool, pages, token, held)

    def _hold(
        self, pool: PoolName, held: list[str], attempt: int, generation: int, token: int
    ) -> bool:
        """Schedule ``held`` to be removed again; False when it is not."""
        self.stats["remove_held"] += len(held)
        if generation != self._generation:  # dropped while the call ran
            return False
        if (
            attempt >= len(self.RETRY_DELAYS_S)
            or len(self._retries) >= self.QUEUE_LIMIT
        ):
            self.stats["remove_abandoned"] += len(held)
            return False
        self._retry_seq += 1
        heapq.heappush(
            self._retries,
            (
                self._clock() + self.RETRY_DELAYS_S[attempt],
                self._retry_seq,
                pool,
                list(held),
                attempt + 1,
                token,
            ),
        )
        return True

    def _count(
        self, op: str, pool: PoolName, ops: int, pages: int, misses: int
    ) -> None:
        self.stats[f"{op}_ops"] += ops
        self.stats[f"{op}_pages"] += pages
        self.stats[f"{op}_misses"] += misses
        name = _pool_name(pool)
        counts = self.pool_stats.setdefault((op, name), [0, 0, 0])
        counts[0] += ops
        counts[1] += pages
        counts[2] += misses

    def _maybe_log(self) -> None:
        now = time.monotonic()
        if now - self._last_log < self.LOG_INTERVAL_S:
            return
        self._last_log = now
        logger.info(
            "HiCache storage maintenance: %s qsize=%d retries=%d "
            "by_pool(ops/pages/misses): %s",
            " ".join(f"{k}={v}" for k, v in self.stats.items()),
            self._queue.qsize(),
            len(self._retries),
            " ".join(
                f"{op}:{pool}={n}/{p}/{m}"
                for (op, pool), (n, p, m) in self.pool_stats.items()
            ),
        )


class StorageTouchOnHit:
    """SGLANG_HICACHE_STORAGE_TOUCH_INTERVAL: touch the stored pages of a device hit."""

    # Node stamps kept at most; a forgotten node is touched again at its next hit.
    MAX_TRACKED_NODES = 1_000_000
    LOG_INTERVAL_S = 60.0

    def __init__(
        self,
        cache: UnifiedRadixCache,
        interval_s: float,
        maintenance: StorageMaintenance,
    ):
        self._cache = cache
        self.interval_s = interval_s
        self._maintenance = maintenance
        self._touched_at: OrderedDict[NodeId, float] = OrderedDict()
        # Window pages SGLANG_HICACHE_STORAGE_SWA_WINDOWS_PER_PATH removed (or is
        # removing) from storage: never touched, since a touch would make the
        # backend hold them against the removal.
        self.removed: Optional[RemovedWindowPages] = None
        self._last_log = time.monotonic()
        self.touches = 0
        self.pages = 0

    def _window_pools(self) -> list[tuple[PoolName, int]]:
        cache = self._cache
        pools = []
        for slot in cache.window_slots():
            component = cache.components[slot]
            pools.append((component.pool_name, component.full_window_pages))
        return pools

    def on_device_hit(self, node_id: NodeId) -> None:
        """Touch, in storage, the pages of every node on the root path of
        ``node_id`` not touched within the interval: the Full KV pages and the
        pages of each KV-indexed sidecar; when the deepest node is among them,
        also the window ending there in every window pool and its sidecars,
        minus the pages of it already removed."""
        if not self._maintenance.supports(TOUCH):
            return
        tree_core = self._cache.tree_core
        now = time.monotonic()
        windows = self._window_pools()
        tail_need = max((pages for _, pages in windows), default=0)
        stale_pages: list[str] = []
        tail: list[str] = []  # the path's last pages, deepest first
        deepest_stale: Optional[bool] = None
        touched_at = self._touched_at
        (path,) = tree_core.collect_path_info([node_id])
        for info in reversed(path):
            hash_values = tree_core.get_hash_values(info.node_id)
            if not hash_values:
                continue
            if len(tail) < tail_need:
                tail.extend(reversed(hash_values[-(tail_need - len(tail)) :]))
            last = touched_at.get(info.node_id)
            if last is None or now - last >= self.interval_s:
                touched_at[info.node_id] = now
                touched_at.move_to_end(info.node_id)
                stale_pages.extend(hash_values)
                if deepest_stale is None:
                    deepest_stale = True
            elif deepest_stale is None:
                deepest_stale = False
        # Stamps are in touch order; one a full interval old means the same as
        # none, so only nodes touched within the interval stay tracked.
        while touched_at and (
            len(touched_at) > self.MAX_TRACKED_NODES
            or now - next(iter(touched_at.values())) >= self.interval_s
        ):
            touched_at.popitem(last=False)
        if not stale_pages:
            return
        specs = list(self._cache.sidecar_pool_specs)
        maintenance = self._maintenance
        maintenance.touch(PoolName.KV, stale_pages)
        for spec in specs:
            if spec.indices_from_pool == PoolName.KV:
                maintenance.touch(spec.pool_name, stale_pages)
        if deepest_stale:
            tail.reverse()
            removed = self.removed
            for pool, window_pages in windows:
                pages = tail[-window_pages:]
                if removed is not None:
                    pages = [page for page in pages if (pool, page) not in removed]
                maintenance.touch(pool, pages)
                for spec in specs:
                    if spec.indices_from_pool == pool:
                        maintenance.touch(spec.pool_name, pages)
        self.touches += 1
        self.pages += len(stale_pages)
        if now - self._last_log >= self.LOG_INTERVAL_S:
            self._last_log = now
            logger.info(
                "HiCache storage touch on hit: touches=%d pages=%d tracked_nodes=%d",
                self.touches,
                self.pages,
                len(touched_at),
            )
