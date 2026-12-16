# AirSim CityEnviron on Vast (item 2, independent physics check) - notes from the MAQAC session, 7 Nov 2026
- Image: abdulmannan617/airsim-city-wine:1.8.1-wine11-dxvk3.1.1
  digest sha256:8ad0d8cec214974a8b8150efe610fdddb43c227f71beb46e38613a723ebb482f
- Rent only boxes with NVIDIA driver >= 595 (575 froze the renderer in 3/4 tests; 576-594 untested). The vastai CLI
  driver_version filter fails: use the Python filter in ~/kfupm_ws/maqac-vehcom/cloud/vast_airsim/README.md.
- Run city-flytest once on any new GPU/driver before a campaign.
- Recipe (read-only, copy into this tree): ~/kfupm_ws/maqac-vehcom/cloud/vast_airsim/{README.md, rent_box.sh,
  box_setup.sh, box_campaign.sh, monitor.sh}. Mission list: "NAME N_VEHICLES ARGS..." per line; per mission
  result.json; resumable.
- Wind: AirSim 1.8.1 simSetWind(Vector3r(n, e, d)) is uniform; update it from the bridge loop every sub-step from the
  wind field at the drone position; log the applied wind; hover drift test first. Sub-update-rate turbulence is not
  reproduced (limitation).
- Pitfalls: keep-out box -80 36 -339 -235 240 (NED, PlayerStart origin, planner only); simGetCollisionInfo keeps only
  the last contact, poll every sub-step; no pkill -f over ssh; do not pipe a PX4-spawning script into tail.
