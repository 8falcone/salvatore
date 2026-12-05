#!/bin/bash
# Session de banc du cycle 5 : cycle 4 (commit 48d67c4, worktree propre ../tensor-opt-c4) rejoué, puis cycle 5, CPU exclusif.
# Le rejeu du cycle 4 tourne en premier, 11 graines, Rapide et Lourd, plafond cotengra ; le banc du cycle 5 relit son fichier.
cd /home/jules/tensor-opt
chk() { echo "--- ps avant $1 :" ; ps -eo pid,pcpu,comm --sort=-pcpu | head -4; }
sleep 3; chk c4rejeu
(cd ../tensor-opt-c4 && git rev-parse HEAD && git status --short | wc -l && ./target/release/tensor-opt bench --write-seeds /home/jules/tensor-opt/bench/cycle4_rejeu_session5.json) > bench/bench_output_cycle4_rejeu_session5.txt 2>&1
sleep 3; chk c5
./target/release/tensor-opt bench --write-seeds bench/cycle5_seeds.json --write-paths > bench/bench_output_cycle5.txt 2>&1
echo SESSION_FINIE
