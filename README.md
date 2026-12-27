# home-cv-lab

100% offline, LAN-only computer vision pipelines for local RTSP cameras on an Ubuntu GPU host.

## Repository Layout

```text
home-cv-lab/
├── configs/         # Example TOML configs (local configs are gitignored)
├── ingest/          # Threaded RTSP reader (latest-frame buffer + reconnect backoff)
├── common/          # YOLO/depth wrappers, config loader, LAN webhook/TTS alerts, runner
├── pipelines/
│   ├── tv_proximity/
│   └── room_occupancy/
├── deploy/          # systemd unit files pointing to /home/rawatna/venvs/vision/bin/python
└── tests/           # Unit tests (no camera or GPU required)
```

## Quick Start

1. Copy an example config (local `configs/*.toml` files are ignored by git):

   ```bash
   cp configs/tv_proximity.example.toml configs/tv_proximity.toml
   ```

2. Run a pipeline using the vision virtual environment:

   ```bash
   /home/rawatna/venvs/vision/bin/python -m pipelines.tv_proximity \
     --config configs/tv_proximity.toml
   ```

3. Run the unit tests:

   ```bash
   python3 -m unittest discover -s tests -v
   ```

## Systemd Deployment

1. Copy [deploy/env.example](deploy/env.example) to `/etc/home-cv-lab/env` (`chmod 600`) with rotated RTSP credentials.
2. Copy the unit file and enable it:

   ```bash
   sudo cp deploy/home-cv-tv-proximity.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now home-cv-tv-proximity.service
   journalctl -u home-cv-tv-proximity.service -f
   ```
