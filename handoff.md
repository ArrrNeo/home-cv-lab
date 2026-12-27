# Project Handoff: `home-cv-lab` (Local TV-Proximity CV Pipeline)

## Goal
Build a 100% offline, LAN-only computer vision pipeline on the Ubuntu server to monitor Wyze Cam v2 RTSP feeds and detect when a child stays too close to the TV, with zero video leaving the local network. Design the repo so additional camera pipelines (e.g., room occupancy) can be plugged in later.

## Current Hardware & Network State
- **Camera:** Wyze Cam v2 (`Living Room Cam`), MAC `2CAA8E0A946F`
  - **Firmware:** Flashed from stock `4.9.9.3006` to **Thingino** (`thingino-wyze_cam2_t20x_jxf22/jxf23_rtl8189ftv.bin` via `wltechblog/thingino-installers` `wyze-cam-2-sd.zip`).
  - **RTSP Stream:** `rtsp://thingino:thingino@ing-wyze-cam2-a5a5.local/ch0` (verified working with `ffprobe`).
  - **Stream Specs:** `1920x1080`, `20/1` fps (`20 fps`).
  - **Previous LAN IP:** `192.168.4.64` (2.4 GHz SSID `501`).
  - **Hardening TODO:** Rotate default `thingino:thingino` RTSP credentials, assign a static DHCP reservation, and block outbound WAN access for the camera on the router.
- **Host Server:** Ubuntu desktop/server (`rawatna`)
  - **GPU:** NVIDIA GeForce RTX 3080 (10,240 MiB VRAM), idle ~716 MiB used by GNOME/Firefox (~9.5 GB free).
  - **Driver / CUDA:** Driver `535.309.01`, CUDA ceiling `12.2`.
  - **Python Env:** `/home/rawatna/venvs/vision` (`torch` + `torchvision` CUDA `cu121`, `ultralytics`, `opencv-python`). Verified `torch.cuda.is_available() == True`.

## Current Pipeline & Verification Status
- **Refactored modular pipeline:** `pipelines/tv_proximity/` (replaces the earlier single-file `tv_proximity.py` prototype)
  - Uses `yolo11n.pt` on `device=0` with `imgsz=960`, `quantize=16` (FP16), `target_fps = 5.0` (~5 checks/sec via threaded latest-frame reader), `conf_thresh = 0.40`, `min_tv_width_px = 120.0`, `tv_width_in = 66.0`, `min_safe_ft = 6.0`, `hold_seconds = 12.0`, `alert_cooldown_sec = 60.0`.
  - Filters COCO classes `0` (`person`) and `62` (`tv`).
  - Saves one-shot calibration image to `tv_debug.jpg` (configurable via `pipeline.debug_shot_path` or `--debug-shot`).
- **Latest test result:**
  - RTSP pull + GPU inference runs cleanly.
  - `/home/neo/workspace/home-cv-lab/tv_debug.jpg` was generated and detected **2 persons** (bounding boxes verified visually; TV box / calibration still needs inspection and real-world tape-measure verification).

## Repo Structure (Implemented)
```text
home-cv-lab/
├── configs/         # Example TOML configs (local configs gitignored)
├── pipelines/
│   ├── tv_proximity/
│   └── room_occupancy/
├── ingest/          # Threaded RTSP reader (latest-frame buffer + reconnect backoff)
├── common/          # YOLO/depth wrappers, config loader, local webhook/TTS alerts
├── deploy/          # systemd unit files pointing to /home/rawatna/venvs/vision/bin/python
└── tests/           # Unit tests
```