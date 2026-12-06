#!/usr/bin/env bash
# Run every experiment of the replication, in order. Logs: results/logs/
# Usage:  conda activate mrvfl && bash run_all.sh
set -e
cd "$(dirname "$0")"
PY=${PY:-python}   # set PY=/path/to/python to use a specific environment
mkdir -p results/logs

$PY -m pytest -q tests

# Schedulers (Algorithm 2): Mamba is MR-VFL's; LSTM/Transformer only for Fig. 10.
$PY -u experiments/train_scheduler.py | tee results/logs/train_mamba.log
$PY -u experiments/train_scheduler.py --set SCHED_ENCODER=lstm \
    SCHEDULER_CHECKPOINT=./results/scheduler/lstm_fmnist.pt | tee results/logs/train_lstm.log
$PY -u experiments/train_scheduler.py --set SCHED_ENCODER=transformer \
    SCHEDULER_CHECKPOINT=./results/scheduler/transformer_fmnist.pt | tee results/logs/train_transformer.log

for fig in fig5 fig6 fig7 fig8 fig9 fig12; do
    $PY -u experiments/figures.py $fig | tee results/logs/$fig.log
done
$PY -u experiments/fig10_decision_models.py | tee results/logs/fig10.log

for fig in fig5 fig6 fig7 fig8 fig9 fig10 fig11 fig12; do
    $PY experiments/plot.py $fig
done
