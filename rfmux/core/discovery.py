"""Watches the local network for CRS boards, over mDNS.

Internal: to find boards from a script or notebook, use
``rfmux.HardwareMap.discover()``. This is the list behind it, which the
Periscope and record dialogs poll directly, as it costs far less than
building a hardware map.

Boards advertise ``_crs-rfmux._tcp`` on their management interface. The
first call starts one watcher, which the whole process shares. A machine
with no network, or one that blocks mDNS, sees an empty list and no error:
a board can always be named by serial or address instead.
"""

import asyncio
import logging
import threading
import time
from typing import NamedTuple

from zeroconf import InterfaceChoice, IPVersion, ServiceStateChange
from zeroconf.asyncio import (AsyncServiceBrowser, AsyncServiceInfo,
                              AsyncZeroconf)

log = logging.getLogger(__name__)

SERVICE_TYPE = "_crs-rfmux._tcp.local."

# How often each board's records are checked. They come from zeroconf's
# cache until they expire (two minutes, for the address) and from the
# network after that, so this adds little traffic.
RECHECK_S = 10.0
# How long a board has to answer once its records have expired.
ANSWER_MS = 3000


class Board(NamedTuple):
    serial: str
    hostname: str
    address: str


class Watcher:
    """Keeps the list of boards current, on a thread and event loop of its
    own: zeroconf would otherwise attach to a loop already running in the
    caller's thread, such as Jupyter's."""

    def __init__(self, service_type: str = SERVICE_TYPE,
                 interfaces=InterfaceChoice.All):
        self._type = service_type
        self._interfaces = interfaces
        self._boards: dict[str, Board] = {}
        self._follow: dict[str, tuple[asyncio.Task, asyncio.Event]] = {}
        self._started = time.monotonic()
        self._loop = asyncio.new_event_loop()
        self._stop = asyncio.Event()
        self._thread = threading.Thread(target=self._main, daemon=True,
                                        name="rfmux-discovery")
        self._thread.start()

    def boards(self, wait: float = 0.0) -> list[Board]:
        """The boards present now, by serial, once the watcher has been
        listening for ``wait`` seconds."""
        time.sleep(max(0.0, self._started + wait - time.monotonic()))
        return sorted(self._boards.copy().values())

    def close(self) -> None:
        self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join()

    def _main(self) -> None:
        try:
            self._loop.run_until_complete(self._watch())
        except Exception:
            log.warning("board discovery stopped", exc_info=True)
        finally:
            self._boards.clear()
            self._loop.close()

    async def _watch(self) -> None:
        while not self._stop.is_set():
            try:
                azc = AsyncZeroconf(interfaces=self._interfaces,
                                    ip_version=IPVersion.V4Only)
                break
            except (OSError, RuntimeError) as e:
                # No usable interface: there may be one later
                log.debug("mDNS unavailable: %s", e)
                await self._pause(self._stop)
        else:
            return
        try:
            browser = AsyncServiceBrowser(azc.zeroconf, self._type,
                                          handlers=[self._changed])
            await self._stop.wait()
            await browser.async_cancel()
            tasks = [task for task, _ in self._follow.values()]
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            await azc.async_close()

    def _changed(self, zeroconf, service_type, name, state_change) -> None:
        if state_change is ServiceStateChange.Removed:
            if name in self._follow:
                self._follow.pop(name)[0].cancel()
            self._boards.pop(name, None)
        elif name in self._follow:
            self._follow[name][1].set()
        else:
            changed = asyncio.Event()
            task = self._loop.create_task(
                self._follow_board(zeroconf, name, changed))
            self._follow[name] = task, changed

    async def _follow_board(self, zeroconf, name, changed) -> None:
        """Keep one board's entry current. One that loses power says no
        goodbye, and its advertisement alone outlives it by over an hour;
        it is dropped when its address expires and it does not answer."""
        while True:
            changed.clear()
            info = AsyncServiceInfo(self._type, name)
            await info.async_request(zeroconf, ANSWER_MS)
            addresses = info.parsed_addresses(IPVersion.V4Only)
            serial = info.properties.get(b"serial")
            if addresses and serial:
                self._boards[name] = Board(serial.decode(errors="replace"),
                                           info.server.rstrip("."),
                                           addresses[0])
            else:
                self._boards.pop(name, None)
            await self._pause(changed)

    async def _pause(self, event: asyncio.Event) -> None:
        """RECHECK_S, or until the event if that is sooner."""
        try:
            await asyncio.wait_for(event.wait(), RECHECK_S)
        except asyncio.TimeoutError:
            pass


_lock = threading.Lock()
_watcher: Watcher | None = None


def boards(wait: float = 0.0) -> list[Board]:
    """The CRS boards on the network, by serial, without blocking.

    The first call starts the watcher and so finds nothing yet. ``wait``
    gives boards time to answer: it blocks until the watcher has been
    listening for that many seconds, and half a second is ample.
    """
    global _watcher
    with _lock:
        if _watcher is None:
            _watcher = Watcher()
    return _watcher.boards(wait)
