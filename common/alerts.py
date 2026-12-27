"""Local-first alert channels (logging, LAN webhooks, local TTS commands)."""

from __future__ import annotations

import ipaddress
import json
import logging
import subprocess
import time
import urllib.request
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AlertEvent:
    """Structured event emitted by a CV pipeline."""

    pipeline: str
    event_type: str
    message: str
    metadata: dict[str, Any] = field(default_factory=dict)
    timestamp: float = field(default_factory=time.time)

    def to_dict(self) -> dict[str, Any]:
        return {
            "pipeline": self.pipeline,
            "event_type": self.event_type,
            "message": self.message,
            "metadata": self.metadata,
            "timestamp": self.timestamp,
        }


class AlertChannel(ABC):
    """Abstract sink for pipeline alerts."""

    @abstractmethod
    def send(self, event: AlertEvent) -> None:
        """Deliver an alert event."""


class LogAlertChannel(AlertChannel):
    """Emit alerts through Python's standard logging framework."""

    def __init__(self, level: int = logging.WARNING) -> None:
        self._level = level

    def send(self, event: AlertEvent) -> None:
        logger.log(
            self._level,
            "ALERT [%s/%s] %s | metadata=%s",
            event.pipeline,
            event.event_type,
            event.message,
            event.metadata,
        )


def is_lan_url(url: str) -> bool:
    """Return True if ``url`` targets loopback, a ``.local``/``.lan`` host, or an RFC1918/ULA IP."""
    parsed = urlsplit(url)
    host = parsed.hostname
    if not host:
        return False
    lowered = host.lower()
    if lowered in {"localhost"} or lowered.endswith(".local") or lowered.endswith(".lan"):
        return True
    try:
        ip = ipaddress.ip_address(lowered)
    except ValueError:
        return False
    return ip.is_private or ip.is_loopback or ip.is_link_local


class WebhookAlertChannel(AlertChannel):
    """Send JSON POST alerts to a local LAN endpoint (e.g., Hubitat or Home Assistant)."""

    def __init__(
        self,
        url: str,
        *,
        timeout_sec: float = 3.0,
        headers: dict[str, str] | None = None,
        allow_non_lan: bool = False,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        if not allow_non_lan and not is_lan_url(url):
            raise ValueError(
                f"Refusing non-LAN webhook URL '{url}' (set allow_non_lan=true to override)"
            )
        self._url = url
        self._timeout_sec = timeout_sec
        self._headers = dict(headers or {})
        self._opener = opener or urllib.request.urlopen

    def send(self, event: AlertEvent) -> None:
        body = json.dumps(event.to_dict()).encode("utf-8")
        req_headers = {"Content-Type": "application/json", **self._headers}
        req = urllib.request.Request(
            self._url,
            data=body,
            headers=req_headers,
            method="POST",
        )
        with self._opener(req, timeout=self._timeout_sec) as resp:
            status = getattr(resp, "status", None)
            if status is not None and status >= 400:
                raise RuntimeError(f"Webhook returned HTTP {status}")


class CommandTTSAlertChannel(AlertChannel):
    """Trigger a local TTS or notification binary without invoking a shell."""

    def __init__(
        self,
        command: Sequence[str],
        *,
        timeout_sec: float = 10.0,
        runner: Callable[..., Any] = subprocess.run,
    ) -> None:
        if not command:
            raise ValueError("TTS command template must be non-empty")
        self._command = list(command)
        self._timeout_sec = timeout_sec
        self._runner = runner

    def send(self, event: AlertEvent) -> None:
        rendered = [
            part.format(
                message=event.message,
                pipeline=event.pipeline,
                event_type=event.event_type,
            )
            for part in self._command
        ]
        self._runner(rendered, check=True, timeout=self._timeout_sec)


class AlertDispatcher:
    """Fans out alerts to configured channels with cooldown and error isolation."""

    def __init__(
        self,
        channels: Sequence[AlertChannel],
        *,
        cooldown_sec: float = 0.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._channels = list(channels)
        self._cooldown_sec = max(0.0, cooldown_sec)
        self._clock = clock
        self._last_sent: dict[tuple[str, str], float] = {}

    @property
    def channels(self) -> list[AlertChannel]:
        return list(self._channels)

    def emit(self, event: AlertEvent) -> bool:
        """Deliver ``event`` unless suppressed by cooldown. Returns True if dispatched."""
        key = (event.pipeline, event.event_type)
        now = self._clock()
        last = self._last_sent.get(key)
        if last is not None and self._cooldown_sec > 0.0 and (now - last) < self._cooldown_sec:
            return False

        self._last_sent[key] = now
        for channel in self._channels:
            try:
                channel.send(event)
            except Exception:
                logger.exception(
                    "Alert channel %s failed for %s/%s",
                    type(channel).__name__,
                    event.pipeline,
                    event.event_type,
                )
        return True

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> AlertDispatcher:
        cfg = config or {}
        cooldown_sec = float(cfg.get("cooldown_sec", 0.0))
        channels: list[AlertChannel] = []

        log_cfg = cfg.get("log", {"enabled": True})
        if log_cfg.get("enabled", True):
            channels.append(LogAlertChannel())

        webhook_cfg = cfg.get("webhook", {})
        if webhook_cfg.get("enabled", False):
            channels.append(
                WebhookAlertChannel(
                    url=str(webhook_cfg["url"]),
                    timeout_sec=float(webhook_cfg.get("timeout_sec", 3.0)),
                    headers=webhook_cfg.get("headers"),
                    allow_non_lan=bool(webhook_cfg.get("allow_non_lan", False)),
                )
            )

        tts_cfg = cfg.get("tts", {})
        if tts_cfg.get("enabled", False):
            channels.append(
                CommandTTSAlertChannel(
                    command=list(tts_cfg["command"]),
                    timeout_sec=float(tts_cfg.get("timeout_sec", 10.0)),
                )
            )

        if not channels:
            channels.append(LogAlertChannel())

        return cls(channels=channels, cooldown_sec=cooldown_sec)
