# Lambda Parameter Study - User Guide

## Overview

Successfully implemented lambda (λ) parameter to control the weighting between feature reconstruction loss and structural reconstruction loss in the NIMBLE autoencoder model.

**New Loss Function**:
```
loss = L(Reconstructed Features) + λ × L(Structural Reconstruction)
```

- **λ < 1.0**: Prioritizes feature reconstruction
- **λ = 1.0**: Equal weighting (original behavior, default)
- **λ > 1.0**: Prioritizes structural reconstruction

---

## What Was Changed

### Model Modifications

**File**: [autoencoder_graphsage_denosing.py](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/model/autoencoder_graphsage_denosing.py)

**Changes Made**:
1. Added `lambda_weight` parameter to `GMAEModel.__init__` (line 44)
2. Stored as `self._lambda_weight` with default value of 1.0
3. Modified loss calculation at line 171: `loss += self._lambda_weight * self.recon_loss(y_pred, y)`
4. Updated `build_model()` function to extract `lambda_weight` from args

**Backward Compatibility**: Default λ=1.0 maintains original behavior when parameter not specified.

---

## How to Run Experiments

### Step 1: Train Models with Different Lambda Values

Run the experiment script to train models across all lambda values and datasets:

```bash
cd c:\CODE\WORKSPACE\PYTHON\NIMBLE
python lambda_sensitivity_experiment.py
```

**What it does**:
- Tests λ = [0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
- Trains on all 3 datasets (streamspot, wget, trace)
- Uses best hyperparameters from previous sensitivity study:
  - **streamspot**: epochs=5, hidden_dim=256, layers=4
  - **wget**: epochs=2, hidden_dim=128, layers=4
  - **trace**: epochs=50, hidden_dim=64, layers=3
- Saves checkpoints to `lambda_results/` directory
- Generates experiment summary CSV

**Output**:
- Checkpoints: `lambda_results/checkpoint_{dataset}_lambda_{value}.pt`
- Summary: `lambda_results/lambda_experiments_summary.csv`

**Estimated Time**:
- StreamSpot: ~5-10 minutes per lambda (6 lambdas × ~7.5 min ≈ 45 min)
- Wget: ~2-5 minutes per lambda (6 lambdas × ~3.5 min ≈ 21 min)
- Trace: ~60-90 minutes per lambda (6 lambdas × ~75 min ≈ 7.5 hours)
- **Total**: ~8-9 hours for all experiments

### Step 2: Evaluate Trained Models

After training, evaluate each checkpoint to get performance metrics. You'll need to run evaluation for each checkpoint:

```bash
# Example for one checkpoint:
python diy_eval.py --dataset trace --checkpoint lambda_results/checkpoint_trace_lambda_1.0.pt

# You'll need to run this for all checkpoints (18 total: 3 datasets × 6 lambda values)
```

**Save evaluation results** as: `lambda_results/{dataset}_lambda_{value}_metrics.csv`

### Step 3: Analyze Results

Once all evaluations are complete, run the analysis script:

```bash
python analyze_lambda_results.py
```

**What it generates**:
- **Tables (CSV + LaTeX)**:
  - `lambda_analysis/table_lambda_comprehensive.csv` - All results
  - `lambda_analysis/table_lambda_best.csv` - Best lambda per dataset
  
- **Figures (PNG + PDF)**:
  - `lambda_analysis/figure_lambda_performance.{png,pdf}` - Performance vs lambda curves
  - `lambda_analysis/figure_lambda_comparison.{png,pdf}` - Cross-dataset comparison
  - `lambda_analysis/figure_lambda_heatmap.{png,pdf}` - Sensitivity heatmap

---

## Manual Testing (Single Lambda)

To test a specific lambda value manually:

```bash
cd c:\CODE\WORKSPACE\PYTHON\NIMBLE
python train.py --dataset trace --lambda_weight 2.5 --max_epoch 50
```

Then evaluate:
```bash
python diy_eval.py --dataset trace --checkpoint checkpoints/checkpoint-trace.pt
```

---

## Expected Results

Based on the loss formulation, we expect:

**Low Lambda (λ < 1.0)**:
- Emphasizes feature reconstruction quality
- May sacrifice some structural accuracy
- Potentially better for datasets with noisy edges

**Lambda = 1.0**:
- Balanced approach (current default)
- Equal importance to both loss components

**High Lambda (λ > 1.0)**:
- Emphasizes structural reconstruction
- May sacrifice some feature reconstruction quality
- Potentially better for datasets where topology is critical

---

## Using Lambda in Your Own Scripts

### Example 1: Direct Model Usage

```python
from model.autoencoder_graphsage_denosing import GMAEModel

model = GMAEModel(
    n_dim=10,
    e_dim=5,
    hidden_dim=64,
    n_layers=2,
    n_heads=2,
    activation='prelu',
    feat_drop=0.1,
    negative_slope=0.2,
    residual=True,
    norm='BatchNorm',
    lambda_weight=2.5  # <-- Set your lambda value here
)
```

### Example 2: Using build_model with Args

```python
from utils.config import build_args
from model.autoencoder_graphsage_denosing import build_model

args = build_args()
args.dataset = 'trace'
args.lambda_weight = 2.5  # <-- Set lambda in args

model = build_model(args)
```

### Example 3: Command Line

```bash
python train.py --dataset trace --lambda_weight 2.5
```

---

## Files Created

### Model Files
- [autoencoder_graphsage_denosing.py](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/model/autoencoder_graphsage_denosing.py) - Modified with lambda parameter

### Experiment Scripts
- [lambda_sensitivity_experiment.py](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/lambda_sensitivity_experiment.py) - Run experiments
- [analyze_lambda_results.py](file:///c:/CODE/WORKSPACE/PYTHON/NIMBLE/analyze_lambda_results.py) - Analyze results

### Documentation
- [implementation_plan.md](file:///C:/Users/bowen/.gemini/antigravity/brain/a5d78b25-4e51-4b72-8eab-6c5b11d91260/implementation_plan.md) - Detailed implementation plan

---

## Troubleshooting

**Issue**: Model doesn't use lambda parameter
- **Solution**: Make sure you're using the updated model file and passing `lambda_weight` in args

**Issue**: Experiment script fails
- **Solution**: Check that `dgl` and other dependencies are installed in your conda environment

**Issue**: Analysis script reports no results
- **Solution**: Ensure you've run evaluations on all checkpoints and saved metrics as CSV files in `lambda_results/`

---

## Next Steps

1. **Run the experiments**: `python lambda_sensitivity_experiment.py`
2. **Evaluate all checkpoints**: Use `diy_eval.py` for each checkpoint
3. **Analyze results**: `python analyze_lambda_results.py`
4. **Review findings**: Check generated tables and figures
5. **Select optimal lambda**: Based on your dataset and priorities

---

**Implementation Status**: ✅ Complete and ready to use

Lambda parameter is fully integrated into the model. You can now run experiments to determine the optimal weighting for your specific datasets.
