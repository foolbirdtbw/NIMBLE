
# Noise Rate Sensitivity Analysis Report

## Summary Statistics

Total Experiments: 27
Datasets: streamspot, wget, trace
Noise Rates Tested: [10, 20, 30, 40, 50, 60, 70, 80, 90]

## Key Findings


### Streamspot
- Best Noise Rate: 20% (AUC: 0.9830)
- Worst Noise Rate: 90% (AUC: 0.9801)
- Performance Range: 0.30% improvement
- Mean AUC: 0.9813 ¡À 0.0010
- Mean Training Time: 39.95s ¡À 0.54s

### Wget
- Best Noise Rate: 40% (AUC: 0.8772)
- Worst Noise Rate: 60% (AUC: 0.8729)
- Performance Range: 0.49% improvement
- Mean AUC: 0.8755 ¡À 0.0013
- Mean Training Time: 19.85s ¡À 0.45s

### Trace
- Best Noise Rate: 20% (AUC: 0.9997)
- Worst Noise Rate: 10% (AUC: 0.9996)
- Performance Range: 0.01% improvement
- Mean AUC: 0.9996 ¡À 0.0000
- Mean Training Time: 115.02s ¡À 1.24s

## Output Files

### Figures (PNG + PDF)
1. `fig1_noiserate_vs_auc`: Line plot showing AUC vs noise rate
2. `fig2_noiserate_vs_f1`: Line plot showing F1 vs noise rate  
3. `fig3_auc_heatmap`: Heatmap of AUC across datasets and noise rates
4. `fig4_time_analysis`: Training and evaluation time analysis
5. `fig5_metrics_boxplot`: Distribution of performance metrics

### Tables (LaTeX)
1. `table1_summary_stats.tex`: Summary statistics across all noise rates
2. `table2_optimal_configs.tex`: Optimal noise rate per dataset
3. `table3_full_results.tex`: Complete experimental results

## Recommendations

Based on the analysis:
- **Streamspot**: Use 20% noise rate for optimal performance
- **Wget**: Use 40% noise rate for optimal performance
- **Trace**: Use 20% noise rate for optimal performance
