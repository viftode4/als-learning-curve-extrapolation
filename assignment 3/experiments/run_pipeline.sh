#!/bin/bash
# Sequential pipeline: EXP-021 submit → EXP-022 train → EXP-022 submit → ensemble
set -e
cd "G:/Projects/ALS Alternative learning strategies/assignment 3"

echo "=== Step 1: EXP-021 submit ==="
python experiments/exp021_submit.py
echo ""

echo "=== Step 2: EXP-022 transformer training ==="
python experiments/exp022_transformer.py
echo ""

echo "=== Step 3: EXP-022 submit ==="
python experiments/exp022_submit.py
echo ""

echo "=== Step 4: CNN + Transformer ensemble ==="
python experiments/exp023_ensemble.py
echo ""

echo "=== PIPELINE COMPLETE ==="
