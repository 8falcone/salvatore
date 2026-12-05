#!/bin/sh
cd /home/jules/tensor-opt
.venv/bin/python bench/omeco_bench.py salvatore && .venv/bin/python bench/omeco_bench.py omeco && .venv/bin/python bench/omeco_bench.py omeco_defaut
