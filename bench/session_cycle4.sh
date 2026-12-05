#!/bin/bash
# Session de banc du cycle 4 : références cycle 2 rejouées puis cycle 4, dans cet ordre, CPU exclusif.
cd /home/jules/tensor-opt
chk() { echo "--- ps avant $1 :" ; ps -eo pid,pcpu,comm --sort=-pcpu | head -4; }
sleep 3; chk c2defaut
(cd ../tensor-opt-c2 && ./target/release/tensor-opt c2rejeu ../tensor-opt/bench/cycle2_rejeu_defaut.json) 
sleep 3; chk c2plafond
(cd ../tensor-opt-c2 && ./target/release/tensor-opt c2rejeu ../tensor-opt/bench/cycle2_rejeu_plafond.json --cap)
sleep 3
./target/release/tensor-opt bench --write-seeds bench/cycle4_seeds.json --write-paths
echo SESSION_FINIE
