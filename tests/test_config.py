"""Tests for common.config."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from common.config import expand_env_vars, load_config


class ConfigTests(unittest.TestCase):
    def test_expand_env_vars_uses_env_and_defaults(self) -> None:
        raw = {
            "url": "${CAM_URL:-rtsp://default/ch0}",
            "nested": ["${TOKEN}", "prefix-${MISSING:-fallback}-suffix"],
            "number": 42,
        }
        expanded = expand_env_vars(raw, env={"TOKEN": "secret123"})
        self.assertEqual(expanded["url"], "rtsp://default/ch0")
        self.assertEqual(expanded["nested"], ["secret123", "prefix-fallback-suffix"])
        self.assertEqual(expanded["number"], 42)

    def test_expand_env_vars_prefers_non_empty_env_over_default(self) -> None:
        expanded = expand_env_vars(
            {"url": "${CAM_URL:-rtsp://default/ch0}"},
            env={"CAM_URL": "rtsp://override/ch0"},
        )
        self.assertEqual(expanded["url"], "rtsp://override/ch0")

    def test_expand_env_vars_raises_for_unset_required_var(self) -> None:
        with self.assertRaises(ValueError):
            expand_env_vars({"url": "${REQUIRED_VAR}"}, env={})

    def test_load_example_toml_configs(self) -> None:
        repo_root = Path(__file__).resolve().parent.parent
        tv_cfg = load_config(repo_root / "configs" / "tv_proximity.example.toml", env={})
        self.assertIn("camera", tv_cfg)
        self.assertEqual(tv_cfg["pipeline"]["tv_width_in"], 66.0)
        self.assertEqual(tv_cfg["detector"]["classes"], [0, 62])

        occ_cfg = load_config(repo_root / "configs" / "room_occupancy.example.toml", env={})
        self.assertEqual(occ_cfg["pipeline"]["room_name"], "living_room")

    def test_load_json_and_toml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            json_path = Path(tmp) / "cfg.json"
            json_path.write_text('{"a": "${VAL:-1}"}', encoding="utf-8")
            self.assertEqual(load_config(json_path, env={}), {"a": "1"})

            toml_path = Path(tmp) / "cfg.toml"
            toml_path.write_text('[camera]\nurl = "${URL:-rtsp://lan/ch0}"\n', encoding="utf-8")
            self.assertEqual(
                load_config(toml_path, env={}),
                {"camera": {"url": "rtsp://lan/ch0"}},
            )


if __name__ == "__main__":
    unittest.main()
