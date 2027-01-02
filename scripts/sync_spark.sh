#!/bin/sh
# copy Spark results to L: every 5 min over the LAN alias
while true; do
  scp -q -r spark-lan:equilens/results/. /l/EquiLens/results/ 2>/dev/null
  sleep 300
done
