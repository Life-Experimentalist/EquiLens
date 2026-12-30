#!/bin/sh
# Pull the Spark results to the laptop every 5 minutes. Safe to unplug the Spark.
while true; do
  scp -q -r spark:equilens/results/. /l/EquiLens/results/ 2>/dev/null
  sleep 300
done
