#!/usr/bin/env bash
# Reruns all experiments, reading the dataset from S3 and writing results to S3.
# Usage: BUCKET=my-bucket bash deployment/aws/scripts/rerun.sh
set -euo pipefail
: "${BUCKET:?set BUCKET first}"
cd "$HOME/llm-router"
for f in router_dataset.csv final_test_predictions.csv; do
  aws s3 cp "s3://$BUCKET/raw/$f" "dataset/$f"
done
for s in experiments/baseline/0*.py experiments/proposed/0*.py; do
  echo "== $s"; bash deployment/aws/scripts/run_exp.sh python "$s"
done
aws s3 sync dataset/prepared "s3://$BUCKET/processed/"
aws s3 sync results "s3://$BUCKET/results/" --exclude "*azure*" --exclude "*local*"
aws s3 sync reports "s3://$BUCKET/results/reports/" --exclude "*azure*"
