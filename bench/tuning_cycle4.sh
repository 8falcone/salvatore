#!/bin/bash
# Réglage du cycle 4, ENTRAINEMENT SEULEMENT, Rapide, 5 graines. Chaque réglage essayé est consigné dans bench/tuning_cycle4.txt
cd /home/jules/tensor-opt
for cfg in "--wave 0.25 --sa 0.6" "--wave 0.25 --cont 0" "--wave 0.25 --cont 4"; do
  sleep 3
  echo "=== $cfg" >> bench/tuning_cycle4.txt
  ./target/release/tensor-opt bench --train --rapide --seeds 5 $cfg 2>&1 | grep -E "^\[|rust cycle4 Rapide  |^rust cycle4 Rapide|PROPRETE" >> bench/tuning_cycle4.txt
done
echo FINI >> bench/tuning_cycle4.txt
