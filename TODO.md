# TODO

## Detection & Calibration
- [ ] **Upgrade YOLO model size:** Test `yolo11s.pt` or `yolo11m.pt` on the RTX 3080 (~9.5 GB free VRAM) to improve recall on seated/partially occluded people (e.g., on the couch) and reduce false positives (e.g., the hallway coat rack detected as `person 0.66`).
- [ ] **Add floor danger-zone polygon (ROI) to `tv_proximity`:** Because the camera is fixed and the TV is wall-mounted at an angle, a tape-measure-calibrated 6 ft floor polygon in front of the TV will be much more accurate than 2D pixel distance from the TV's bottom edge.
- [ ] **Add shared ignore-zone polygons:** Support configurable exclusion polygons (e.g., around the hallway coat rack) in `common/` so both `tv_proximity` and `room_occupancy` ignore static false-positive areas.
- [ ] **Real-world tape-measure calibration:** Verify the 6 ft threshold on the living room floor/rug with a live walk-test and update `configs/tv_proximity.toml`.

## Alerting & Pipelines
- [ ] **Audit too-close snapshots (`debug/audit/`):** Collect and review timestamped `too_close_*.jpg` captures in `--log-level DEBUG` mode until alert accuracy reaches 100% (zero false positives).
- [ ] **Optional kids-only rule:** Define person-height / bounding-box rules (calibrated against the TV/floor) if we want alerts/actions to trigger only for kids and ignore adults.
- [ ] **Auto-pause TV action:** Once audited rules are verified, wire up local LAN TV pause automation (e.g., local Home Assistant / Hubitat webhook or direct LAN TV control) to automatically pause playback when someone stays too close.
- [ ] **Configure local alert sink:** Enable a LAN-only webhook (e.g., Hubitat / Home Assistant) and/or local TTS announcement (`espeak-ng` / LAN speaker) in `configs/tv_proximity.toml`.
- [ ] **Validate `room_occupancy` pipeline:** Tune `enter_hold_seconds` / `leave_hold_seconds` and add coat-rack exclusion before enabling in production.

## Camera & Deployment Hardening
- [ ] **Rotate Thingino credentials:** Replace default `thingino:thingino` RTSP credentials and store the updated URL in `/etc/home-cv-lab/env` (`chmod 600`).
- [ ] **Static DHCP reservation:** Pin MAC `2CAA8E0A946F` to a fixed LAN IP on the router (and optionally update the router nickname to `Living Room Cam`).
- [ ] **Block camera WAN access:** Add a router firewall rule blocking outbound internet access for the camera.
- [ ] **Enable `systemd` service:** Install `deploy/home-cv-tv-proximity.service` and verify restart/logging behavior via `journalctl`.
