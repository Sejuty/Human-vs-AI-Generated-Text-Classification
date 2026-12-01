#!/bin/zsh
set -e
cd /Users/sejuty/home/human_ai
source .venv/bin/activate
unset QUICK
export PYTHONUNBUFFERED=1 PYTHONWARNINGS=ignore
step() { local n=$1; shift; echo "=== $(date +%T) START $n: $*"; /usr/bin/time -p "$@" > logs_run/$n.log 2>&1; echo "=== $(date +%T) DONE $n"; }
step 00_selftests zsh -c 'for t in topsis fuzzify weights stats; do python src/$t.py; done'
step 01_data_prep python src/data_prep.py --from-dataset
step 02_train python src/train.py
step 03_train_candidates python src/train_candidates.py
step 04_train_advanced python src/train_advanced.py
step 05_benchmark python src/benchmark.py
step 06_select_model python src/select_model.py
step 07_validate_lime python src/validate_lime.py
step 08_make_figures python src/make_figures.py
step 09_surface_baseline python src/surface_baseline.py
step 10_vocab_split python src/vocab_split.py
step 11_lime_ground_truth python src/lime_ground_truth.py
step 12_repeated_splits python src/repeated_splits.py
step 13_generalisation python src/generalisation.py
python src/paper_numbers.py > numbers.txt 2> logs_run/14_paper_numbers.err
echo "=== $(date +%T) ALL DONE"
