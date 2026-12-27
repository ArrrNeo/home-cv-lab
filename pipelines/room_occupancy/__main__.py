"""CLI entrypoint for the room occupancy pipeline."""

from __future__ import annotations

import argparse

from common.config import load_config
from common.pipeline import configure_logging
from pipelines.room_occupancy.pipeline import RoomOccupancyConfig, build_room_occupancy_runner


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the local room occupancy CV pipeline.")
    parser.add_argument(
        "--config",
        required=True,
        help="Path to TOML/JSON/YAML config file (see configs/room_occupancy.example.toml).",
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
    config = RoomOccupancyConfig.from_dict(raw_cfg)
    runner = build_room_occupancy_runner(config)
    runner.run()


if __name__ == "__main__":
    main()
