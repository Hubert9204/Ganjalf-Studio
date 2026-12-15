# SPDX-License-Identifier: AGPL-3.0-only
"""Ganjalf: the devices that are connected now, and how to give one of them an order.

A device calls the server and keeps a question open (a long poll); an order is the answer to it. So
nothing on a device listens, and it works through any router. Both directions are signed: the pairing
code makes a key that never travels, and each request and answer of a session has a number, so an old
one cannot be played again. What is sent is readable on the wire where Ganjalf itself runs on plain
HTTP; a server with a certificate encrypts this link like everything else.

Lives in memory: after a restart a device connects again by itself.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import secrets
import threading
import time
from collections import OrderedDict
from typing import Any, Awaitable, Callable, Optional

from utils.account_context import AccountContext, current_account, run_as

from .ganjalf_device import PROTOCOL, derive, sign, split_code, unpack

logger = logging.getLogger(__name__)

PAIRING_SECONDS = 10 * 60
MAX_PAIRING_TRIES = 5
CHALLENGE_SECONDS = 60
POLL_SECONDS = 10.0
# A device asks again at once; this long without a question and it is gone (asleep, out of reach).
GONE_SECONDS = 6.0
# And this long after its connection broke: it may only have changed networks.
BROKEN_SECONDS = 2.0
ORDER_SECONDS = 45.0
MAX_WAITING = 1000


class DeviceError(Exception):
    """Something that has to do with the device, in words for the user and the model."""


class Offline(DeviceError):
    """The device is not connected, or went away."""


class NotAccepted(Exception):
    """A request that does not prove who it comes from."""


# --- pairing -------------------------------------------------------------------------------------


class _Pairing:
    def __init__(self, account: AccountContext, code: str):
        self.account = account
        self.public, self.secret = split_code(code)
        self.expires = time.monotonic() + PAIRING_SECONDS
        self.tries = 0
        self.device: Optional[str] = None


_lock = threading.RLock()
_pairings: dict[str, _Pairing] = {}
_challenges: "OrderedDict[str, tuple[str, float]]" = OrderedDict()
_links: dict[str, "Link"] = {}  # by session
_connected: set[Callable[[AccountContext, str], None]] = set()


def on_connect(listener: Callable[[AccountContext, str], None]) -> None:
    _connected.add(listener)


def new_code() -> dict:
    """A code to type on the device: 30 bits that name the pairing, 130 that prove it."""
    code = base64.b32encode(secrets.token_bytes(20)).decode("ascii")
    pairing = _Pairing(current_account(), code)
    with _lock:
        now = time.monotonic()
        for public, old in list(_pairings.items()):
            if old.expires < now or old.account.account_id == pairing.account.account_id:
                _pairings.pop(public)
        _pairings[pairing.public] = pairing
    return {
        "code": "-".join(code[at : at + 4] for at in range(0, len(code), 4)),
        "pairing": pairing.public,
        "seconds": PAIRING_SECONDS,
    }


def pair(about: dict) -> dict:
    """The device proves the code and gets its name; both make the same key from it."""
    from auth.storage import get_account_by_id
    from storage import devices_db as db

    public, nonce = str(about.get("pairing")), str(about.get("nonce"))
    name, platform = str(about.get("name")), str(about.get("platform"))
    with _lock:
        pairing = _pairings.get(public)
        if pairing is None or pairing.expires < time.monotonic():
            raise NotAccepted("the code is unknown or has expired: make a new one in Ganjalf")
        proof = sign(pairing.secret, "pair", public, nonce, name, platform)
        if len(nonce) != 32 or not hmac.compare_digest(str(about.get("sign")), proof):
            pairing.tries += 1
            if pairing.tries >= MAX_PAIRING_TRIES:
                _pairings.pop(public)
            raise NotAccepted("the code is not right")
        _pairings.pop(public)
    account = get_account_by_id(pairing.account.account_id)
    if account is None:
        raise NotAccepted("the account is not active")
    device, theirs = f"{account.account_id}.{secrets.token_hex(8)}", secrets.token_hex(16)
    key = derive(pairing.secret, "device", device, nonce, theirs)
    run_as(
        account,
        db.add_device,
        device,
        " ".join(name.split())[:60] or "Device",
        platform[:40],
        key,
    )
    return {
        "device": device,
        "nonce": theirs,
        "sign": sign(pairing.secret, "paired", public, nonce, theirs, device),
    }


# --- sessions ------------------------------------------------------------------------------------


def challenge(device: str) -> str:
    """Given for any name, so that it does not tell which devices there are."""
    fresh = secrets.token_hex(16)
    with _lock:
        now = time.monotonic()
        while _challenges and (
            len(_challenges) >= MAX_WAITING or next(iter(_challenges.values()))[1] < now
        ):
            _challenges.popitem(last = False)
        _challenges[fresh] = (device, now + CHALLENGE_SECONDS)
    return fresh


def _account_of(device: str) -> Optional[AccountContext]:
    from auth.storage import get_account_by_id
    account_id, _, rest = device.partition(".")
    return get_account_by_id(account_id) if rest else None


def hello(message: dict) -> dict:
    from storage import devices_db as db

    device, given = str(message.get("device")), str(message.get("challenge"))
    about = str(message.get("about"))
    with _lock:
        expected, expires = _challenges.pop(given, ("", 0.0))
    if expected != device or expires < time.monotonic():
        raise NotAccepted("ask again")
    account = _account_of(device)
    key = run_as(account, db.device_key, device) if account is not None else None
    if key is None or not hmac.compare_digest(
        str(message.get("sign")), sign(key, "hello", device, given, about)
    ):
        raise NotAccepted("it is not paired with this Ganjalf")
    facts = json.loads(about)
    if int(facts.get("protocol") or 0) != PROTOCOL:
        raise NotAccepted("its program is of another version: download it again from Ganjalf")
    session = secrets.token_hex(16)
    link = Link(account, device, session, derive(key, "session", given, session), facts)
    with _lock:
        for old in [link for link in _links.values() if link.device == device]:
            old.close("the device connected again")
        _links[session] = link
    run_as(account, db.seen_device, device, str(facts.get("platform") or "")[:40] or None)
    logger.info("device connected: %s", device)
    for listener in list(_connected):
        listener(account, device)
    return {"session": session, "sign": sign(key, "welcome", device, given, session)}


def link_of(session: str) -> Optional["Link"]:
    return _links.get(session)


def live(device: str) -> Optional["Link"]:
    """The link of a device that is there now."""
    with _lock:
        for link in _links.values():
            if link.device == device and link.online:
                return link
    return None


def online_of(account_id: str) -> list[tuple]:
    """The account's devices that are there now, with the folders they allow."""
    with _lock:
        return sorted(
            (link.device, tuple(root["path"] for root in link.roots))
            for link in _links.values()
            if link.account.account_id == account_id and link.online
        )


def need(device: str, name: str) -> "Link":
    link = live(device)
    if link is None:
        raise Offline(f'the device "{name}" is not connected to Ganjalf')
    return link


def drop(device: str, reason: str = "the device was removed") -> None:
    with _lock:
        for link in [link for link in _links.values() if link.device == device]:
            link.close(reason)


def drop_account(account_id: str) -> None:
    with _lock:
        for public, pairing in list(_pairings.items()):
            if pairing.account.account_id == account_id:
                _pairings.pop(public)
        for link in [link for link in _links.values() if link.account.account_id == account_id]:
            link.close("the account is not active")


def reset_for_tests() -> None:
    with _lock:
        for link in list(_links.values()):
            link.close("test")
        _pairings.clear()
        _challenges.clear()


class Order:
    def __init__(self, about: dict, content: Optional[Callable[[list], bytes]]):
        self.about = {**about, "id": secrets.token_hex(8)}
        self.content = content
        self.done = threading.Event()
        self.answer: Optional[bytes] = None
        self.moved = time.monotonic()


class Link:
    """One connected device."""

    def __init__(self, account: AccountContext, device: str, session: str, key: bytes, facts: dict):
        self.account, self.device, self.session, self.key = account, device, session, key
        self.version = str(facts.get("version") or "")[:20]
        self.roots = _roots(facts.get("roots"))
        # The creative apps the user opened to the desktop bridge there (`bridge on APP`); none by default.
        self.bridge = _bridge(facts.get("bridge"))
        self.closed = ""
        self._seen: "OrderedDict[int, None]" = OrderedDict()
        self._highest = 0
        self._asking = 0
        self._last = time.monotonic()
        self._new: list[Order] = []
        self._orders: dict[str, Order] = {}
        self._waiting: list[tuple[asyncio.AbstractEventLoop, asyncio.Future]] = []

    # -- requests of the device -------------------------------------------------------------------

    def check(self, path: str, counter: str, signature: str, body: bytes) -> int:
        """The number of a request that is signed and new."""
        try:
            number = int(counter)
        except ValueError:
            raise NotAccepted("no number") from None
        if self.closed or not hmac.compare_digest(
            signature, sign(self.key, "ask", path, self.session, number, body)
        ):
            raise NotAccepted(self.closed or "not signed")
        with _lock:
            # Two threads of a device can arrive out of order, so a number may be a little behind.
            if number in self._seen or number <= self._highest - 256 or number < 1:
                raise NotAccepted("this request was already made")
            self._seen[number] = None
            self._highest = max(self._highest, number)
            while len(self._seen) > 512:
                self._seen.popitem(last = False)
        self._last = time.monotonic()
        return number

    def answer_sign(self, path: str, number: int, status: int, body: bytes) -> str:
        return sign(self.key, "answer", path, self.session, number, status, body)

    @property
    def online(self) -> bool:
        return not self.closed and (
            self._asking > 0 or time.monotonic() - self._last < GONE_SECONDS
        )

    async def poll(self, news: dict, gone: Callable[[], Awaitable[bool]]) -> list[dict]:
        """The orders for the device, as soon as there are some. ``gone`` says that it hung up: the
        orders then wait for its next question."""
        if "roots" in news:
            self.roots = _roots(news["roots"])
        if "bridge" in news:
            self.bridge = _bridge(news["bridge"])
        loop = asyncio.get_running_loop()
        ready: asyncio.Future = loop.create_future()
        with _lock:
            self._asking += 1
            if not self._new:
                self._waiting.append((loop, ready))
            else:
                ready.set_result(None)
        ends, broken = time.monotonic() + POLL_SECONDS, False
        try:
            while not ready.done() and not broken and time.monotonic() < ends:
                await asyncio.wait([ready], timeout = min(0.5, ends - time.monotonic()))
                broken = await gone()
        finally:
            with _lock:
                self._asking -= 1
                self._last = time.monotonic() - (GONE_SECONDS - BROKEN_SECONDS if broken else 0)
                self._waiting = [entry for entry in self._waiting if entry[1] is not ready]
                orders: list[Order] = []
                if not broken:
                    orders, self._new = self._new, []
        if self.closed:
            raise NotAccepted(self.closed)
        return [order.about for order in orders if not order.done.is_set()]

    def result(self, order_id: str, body: bytes) -> None:
        with _lock:
            order = self._orders.pop(order_id, None)
        if order is not None:
            order.answer = body
            order.done.set()

    def content(self, order_id: str, wanted: list) -> Optional[bytes]:
        with _lock:
            order = self._orders.get(order_id)
        if order is None or order.content is None:
            return None
        order.moved = time.monotonic()
        data = order.content(wanted)
        order.moved = time.monotonic()
        return data

    # -- orders of the server ---------------------------------------------------------------------

    def ask(
        self,
        about: dict,
        *,
        content: Optional[Callable[[list], bytes]] = None,
        seconds: float = ORDER_SECONDS,
        cancel: Optional[threading.Event] = None,
    ) -> list[tuple[dict, bytes]]:
        """Give an order and wait for how it ended. ``seconds`` is how long it may go on without a
        sign of life, not how long it may take."""
        order = Order(about, content)
        with _lock:
            if self.closed:
                raise Offline(self.closed)
            self._orders[order.about["id"]] = order
            self._new.append(order)
            waiting, self._waiting = self._waiting, []
        for loop, ready in waiting:
            with contextlib.suppress(RuntimeError):  # its loop is gone
                loop.call_soon_threadsafe(lambda f = ready: f.done() or f.set_result(None))
        try:
            while not order.done.wait(0.25):
                if cancel is not None and cancel.is_set():
                    raise DeviceError("stopped")
                if not self.online:
                    raise Offline(self.closed or "the device went away")
                if time.monotonic() - order.moved > seconds:
                    raise Offline("the device does not answer")
        finally:
            with _lock:
                self._orders.pop(order.about["id"], None)
                order.done.set()
        if order.answer is None:
            raise Offline(self.closed or "the device went away")
        try:
            items = unpack(order.answer)
            about, _ = items[0]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise DeviceError("the device gave an answer that cannot be read") from exc
        if not about.get("ok"):
            raise DeviceError(str(about.get("error") or "the device refused")[:500])
        return items

    def close(self, reason: str) -> None:
        with _lock:
            self.closed = reason
            _links.pop(self.session, None)
            orders, self._orders = list(self._orders.values()), {}
            waiting, self._waiting = self._waiting, []
        for order in orders:
            order.done.set()
        for loop, ready in waiting:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(lambda f = ready: f.done() or f.set_result(None))


def _roots(raw: Any) -> list[dict]:
    """The folders the user allowed on the device, as it says."""
    return [
        {
            "id": str(root.get("id"))[:40],
            "name": str(root.get("name"))[:120],
            "path": str(root.get("path"))[:500],
            "there": root.get("there") is True,
        }
        for root in (raw if isinstance(raw, list) else [])[:50]
        if isinstance(root, dict)
    ]


def _bridge(raw: Any) -> list[str]:
    """The apps the device opened to the desktop bridge, as it says."""
    return [
        str(app)[:40] for app in (raw if isinstance(raw, list) else [])[:20] if isinstance(app, str)
    ]
