"""
Run sensitivity study ONLY for streamspot to fill in missing training metrics
"""
import sys
sys.path.insert(0, '.')

from comprehensive_test import ModelEvaluator

# Define streamspot-specific configurations based on the sensitivity study
streamspot_config = {
    'dataset': 'streamspot',
    'base': {'h': 256, 'l': 4, 'e': 5},
    'ranges': {
        'h': [128, 256, 384],  # Hidden dimensions to test
        'l': [3, 4, 5],        # Layer counts to test
        'e': [2, 5, 8]         # Epoch counts to test
    }
}

dataset = streamspot_config['dataset']
base = streamspot_config['base']
ranges = streamspot_config['ranges']

methods = []

# 1. Vary Hidden (fix others to base)
for h in ranges['h']:
    m = f"graphsage_denosing_epochs{base['e']}_hiddendim_{h}_numlayers_{base['l']}"
    if m not in methods: 
        methods.append(m)
    
# 2. Vary Layers (fix others to base)
for l in ranges['l']:
    m = f"graphsage_denosing_epochs{base['e']}_hiddendim_{base['h']}_numlayers_{l}"
    if m not in methods: 
        methods.append(m)
    
# 3. Vary Epochs (fix others to base)
for e in ranges['e']:
    m = f"graphsage_denosing_epochs{e}_hiddendim_{base['h']}_numlayers_{base['l']}"
    if m not in methods: 
        methods.append(m)

print(f"Running streamspot sensitivity study with {len(methods)} configurations:")
for m in methods:
    print(f"  - {m}")

# Run evaluator for streamspot only
evaluator = ModelEvaluator(
    datasets=['streamspot'],
    methods=methods,
    base_dir_name='sensitivity_test'
)

print("\nStarting training and evaluation...")
evaluator.run()
df = evaluator.save_results()

print("\n=== Results Summary ===")
print(df[['Dataset', 'Method', 'AUC', 'Training Time (s)', 'Training Memory (MB)']].to_string())
print("\nComplete! Results saved to sensitivity_test/")
