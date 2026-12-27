"""CLI entrypoint for the TV proximity pipeline."""

from __future__ import annotations

import argparse
from dataclasses import replace

from common.config import load_config
from common.pipeline import configure_logging
from pipelines.tv_proximity.pipeline import TVProximityConfig, build_tv_proximity_runner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local TV proximity CV pipeline.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to TOML/JSON/YAML config file (see configs/tv_proximity.example.toml).",
    )
    parser.add_argument(
        "--debug-shot",
        default=None,
        help="Optional override path for the one-shot calibration debug image.",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional maximum number of frames to process before exiting.",
    )
    parser.add_argument(
        "--log-level",
        default="INFO",
        help="Logging verbosity (DEBUG, INFO, WARNING, ERROR).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    configure_logging(args.log_level)

    raw_cfg = load_config(args.config)
    config = TVProximityConfig.from_dict(raw_cfg)
    if args.debug_shot is not None:
        config = replace(config, debug_shot_path=args.debug_shot)

    runner = build_tv_proximity_runner(config)
    runner.run(max_frames=args.max_frames)


if __name__ == "__main__":
    main()
