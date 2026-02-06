"""
Delete streamspot checkpoints to force re-training
"""
import os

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
deleted_count = 0

for method in streamspot_methods:
    checkpoint_dir = os.path.join(sensitivity_dir, method, 'checkpoints')
    if os.path.exists(checkpoint_dir):
        # Delete all .pt files in the checkpoints directory
        for filename in os.listdir(checkpoint_dir):
            if filename.endswith('_streamspot.pt'):
                filepath = os.path.join(checkpoint_dir, filename)
                print(f"Deleting: {filepath}")
                os.remove(filepath)
                deleted_count += 1

print(f"\nDeleted {deleted_count} checkpoint files.")
print("\nNext step: Run the following command in your 'magic' environment:")
print("python comprehensive_test.py")
