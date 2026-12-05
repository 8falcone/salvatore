#!/bin/bash
cd /home/jules/tensor-opt
for cfg in "--wave 0.25" "--wave 1.0" "--wave 2.5"; do
  sleep 3
  echo "=== LOURD $cfg" >> bench/tuning_cycle4.txt
  ./target/release/tensor-opt bench --train --lourd --seeds 3 $cfg 2>&1 | grep -E "^\[|^  rust cycle4|^rust cycle4 Lourd|PROPRETE" | cut -c1-110 >> bench/tuning_cycle4.txt
done
echo FINI2 >> bench/tuning_cycle4.txt
