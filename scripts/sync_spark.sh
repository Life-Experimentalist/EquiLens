#!/bin/sh
# copy Spark results to L: every 5 min; try the LAN alias first, then the WARP one
while true; do
  scp -q -r spark-lan:equilens/results/. /l/EquiLens/results/ 2>/dev/null || scp -q -r spark:equilens/results/. /l/EquiLens/results/ 2>/dev/null
  sleep 300
done
