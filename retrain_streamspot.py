"""
Re-run streamspot sensitivity study to capture missing training metrics
"""
import os
import shutil

# Find all streamspot checkpoints and delete them
sensitivity_dir = './sensitivity_test'

# Method directories for streamspot experiments
streamspot_methods = [
    'graphsage_denosing_epochs5_hiddendim_128_numlayers_4',
    'graphsage_denosing_epochs5_hiddendim_256_numlayers_4',
    'graphsage_denosing_epochs5_hiddendim_384_numlayers_4',
    'graphsage_denosing_epochs5_hiddendim_256_numlayers_3',
    'graphsage_denosing_epochs5_hiddendim_256_numlayers_5',
    'graphsage_denosing_epochs2_hiddendim_256_numlayers_4',
    'graphsage_denosing_epochs8_hiddendim_256_numlayers_4',
]

print("Deleting streamspot checkpoints to force re-training...")
for method in streamspot_methods:
    checkpoint_dir = os.path.join(sensitivity_dir, method, 'checkpoints')
    if os.path.exists(checkpoint_dir):
        # Delete all .pt files in the checkpoints directory
        for filename in os.listdir(checkpoint_dir):
            if filename.endswith('_streamspot.pt'):
                filepath = os.path.join(checkpoint_dir, filename)
                print(f"Deleting: {filepath}")
                os.remove(filepath)

print("\nCheckpoints deleted. Now running streamspot sensitivity study...")

# Import and run the evaluator
from comprehensive_test import ModelEvaluator

# Run only streamspot with its specific methods
evaluator = ModelEvaluator(
    datasets=['streamspot'],
    methods=streamspot_methods,
    base_dir_name='sensitivity_test'
)

print("\nStarting training and evaluation...")
evaluator.run()
df = evaluator.save_results()

print("\n=== Results Summary ===")
print(df[['Dataset', 'Method', 'AUC', 'Training Time (s)', 'Training Memory (MB)']])
print("\nComplete! Check the CSV files in sensitivity_test/")
