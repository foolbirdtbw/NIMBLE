# Cache Issue Explanation and Fix

## The Problem

All trace evaluations showed **identical results** across different lambda values:
- AUC: 0.9998860953274331
- F1: 0.9909742031918808
- TP: 68072, FP: 1226, TN: 614795, FN: 14

This happened because of a **cache file** that was being reused!

## Root Cause

The evaluation code uses a cache file to avoid recomputing KNN distances:
- Cache file: `./eval_result/distance_save_trace.pkl`

In `diy_eval.py` (lines 296-302), the cache deletion only happens when `method_name` is provided:

```python
if method_name:  # <-- This was the problem!
    cache_path = f'./eval_result/distance_save_{dataset_name}.pkl'
    if os.path.exists(cache_path):
        os.unlink(cache_path)
```

Since `batch_evaluate_lambda.py` passes `method_name=None`, the cache was **never deleted** between evaluations!

**Result**: First trace evaluation created cache → all subsequent evaluations used the same cache → identical results

## Fix Applied

Updated `batch_evaluate_lambda.py` to **explicitly delete the cache** before each evaluation:

```python
# CRITICAL: Delete cache file to prevent reusing results
cache_path = f'./eval_result/distance_save_{dataset}.pkl'
if os.path.exists(cache_path):
    os.unlink(cache_path)
    print(f"✓ Deleted cache: {cache_path}")
```

## How to Fix Your Results

### Option 1: Quick Fix (Re-evaluate Trace Only)

```bash
python reevaluate_trace.py
```

This will:
- Re-evaluate all 6 trace checkpoints with cache properly cleared
- Update the full results file automatically
- Take ~15-20 minutes

### Option 2: Full Re-evaluation (All 18 Checkpoints)

If you want to be absolutely sure all results are correct:

```bash
# Delete existing results
rm lambda_results/lambda_evaluation_results.csv

# Delete cache
rm eval_result/distance_save_*.pkl

# Re-run batch evaluation (with fixed cache deletion)
python batch_evaluate_lambda.py
```

This will take ~1.5-2 hours but ensures all results are fresh.

## Verification

After re-evaluation, check that trace results are **different** for different lambda values:

```python
import pandas as pd
df = pd.read_csv('lambda_results/lambda_evaluation_results.csv')
trace = df[df['dataset'] == 'trace']
print(trace[['lambda', 'auc', 'f1_score']])
```

You should see **variation** in the metrics, not identical values.

## Why StreamSpot and Wget Were OK

StreamSpot and Wget use `batch_level_evaluation()` which doesn't use the same caching mechanism, so they were unaffected by this issue.
