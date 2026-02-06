# Quick OOM Fix Summary

## Changes Made to Fix CUDA OOM Error

### 1. Reduced Edge Sampling Threshold
**File**: `model/autoencoder_graphsage_denosing.py` (line 165)
- **Before**: `threshold = min(10000, g.num_nodes())`
- **After**: `threshold = min(5000, g.num_nodes())`
- **Impact**: Reduces memory usage by ~50% for structural reconstruction

### 2. Added Memory Cleanup in Training Loops
**Files**: `train.py` and `lambda_sensitivity_experiment.py`
- Added explicit deletion: `del g, loss`
- Added CUDA cache clearing: `torch.cuda.empty_cache()`
- **Impact**: Prevents memory accumulation across training iterations

### 3. Fixed Edge Sampling Edge Case
**File**: `model/autoencoder_graphsage_denosing.py` (line 167)
- **Before**: `random.sample(range(g.number_of_edges()), threshold)`
- **After**: `random.sample(range(g.number_of_edges()), min(threshold, g.number_of_edges()))`
- **Impact**: Prevents error when graph has fewer edges than threshold

## Try Running Again

```bash
python train.py --dataset trace
```

or for lambda experiments:

```bash
python lambda_sensitivity_experiment.py
```

## If Still OOM

Add at start of your script:
```python
import torch
torch.cuda.set_per_process_memory_fraction(0.8)  # Use only 80% of GPU memory
```

## Verification

Check if changes were applied:
```bash
grep -n "min(5000" model/autoencoder_graphsage_denosing.py
```

Should show line 165 with the new threshold.
