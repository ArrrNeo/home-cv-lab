"""Tests for common.alerts."""

from __future__ import annotations

import json
import unittest
from typing import Any

from common.alerts import (
    AlertChannel,
    AlertDispatcher,
    AlertEvent,
    CommandTTSAlertChannel,
    WebhookAlertChannel,
    is_lan_url,
)


class RecordingChannel(AlertChannel):
    def __init__(self) -> None:
        self.events: list[AlertEvent] = []

    def send(self, event: AlertEvent) -> None:
        self.events.append(event)


class FailingChannel(AlertChannel):
    def send(self, event: AlertEvent) -> None:
        raise RuntimeError("boom")


class FakeResponse:
    def __init__(self, status: int = 200) -> None:
        self.status = status

    def __enter__(self) -> FakeResponse:
        return self

    def __exit__(self, *_args: Any) -> None:
        return None


class AlertTests(unittest.TestCase):
    def test_is_lan_url(self) -> None:
        self.assertTrue(is_lan_url("http://192.168.4.10/hook"))
        self.assertTrue(is_lan_url("http://10.0.0.5:8123/api/webhook"))
        self.assertTrue(is_lan_url("http://hubitat.local/apps/api/1"))
        self.assertTrue(is_lan_url("http://localhost:8080/alert"))
        self.assertFalse(is_lan_url("https://example.com/webhook"))
        self.assertFalse(is_lan_url("http://8.8.8.8/webhook"))

    def test_webhook_rejects_public_url_by_default(self) -> None:
        with self.assertRaises(ValueError):
            WebhookAlertChannel("https://example.com/webhook")

    def test_webhook_sends_json_payload(self) -> None:
        captured: dict[str, Any] = {}

        def fake_open(req: Any, timeout: float) -> FakeResponse:
            captured["url"] = req.full_url
            captured["method"] = req.get_method()
            captured["timeout"] = timeout
            captured["body"] = json.loads(req.data.decode("utf-8"))
            return FakeResponse(200)

        channel = WebhookAlertChannel("http://192.168.4.10/hook", timeout_sec=2.5, opener=fake_open)
        channel.send(AlertEvent(pipeline="tv_proximity", event_type="too_close", message="Too close"))

        self.assertEqual(captured["url"], "http://192.168.4.10/hook")
        self.assertEqual(captured["method"], "POST")
        self.assertEqual(captured["timeout"], 2.5)
        self.assertEqual(captured["body"]["pipeline"], "tv_proximity")

    def test_command_tts_formats_without_shell(self) -> None:
        calls: list[list[str]] = []

        def fake_runner(cmd: list[str], **_kwargs: Any) -> None:
            calls.append(cmd)

        channel = CommandTTSAlertChannel(["espeak-ng", "{message}"], runner=fake_runner)
        channel.send(AlertEvent(pipeline="tv_proximity", event_type="too_close", message="Step back"))
        self.assertEqual(calls, [["espeak-ng", "Step back"]])

    def test_dispatcher_cooldown_and_error_isolation(self) -> None:
        now = [100.0]
        rec = RecordingChannel()
        dispatcher = AlertDispatcher(
            [FailingChannel(), rec],
            cooldown_sec=30.0,
            clock=lambda: now[0],
        )

        event = AlertEvent(pipeline="tv_proximity", event_type="too_close", message="Close")
        self.assertTrue(dispatcher.emit(event))
        self.assertEqual(len(rec.events), 1)

        now[0] = 110.0
        self.assertFalse(dispatcher.emit(event))
        self.assertEqual(len(rec.events), 1)

        now[0] = 131.0
        self.assertTrue(dispatcher.emit(event))
        self.assertEqual(len(rec.events), 2)


if __name__ == "__main__":
    unittest.main()
