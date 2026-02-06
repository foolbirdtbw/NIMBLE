"""
Quick data inspection script for sensitivity test results
"""
import pandas as pd

# Load the full summary data
df = pd.read_csv(r'c:\CODE\WORKSPACE\PYTHON\NIMBLE\sensitivity_test\full_summary_20260107_135907.csv')

print("="*80)
print("SENSITIVITY TEST DATA OVERVIEW")
print("="*80)
print(f"\nData shape: {df.shape}")
print(f"\nColumns: {df.columns.tolist()}")

print("\n" + "="*80)
print("FIRST 30 ROWS")
print("="*80)
print(df.head(30).to_string())

print("\n" + "="*80)
print("SUMMARY STATISTICS")
print("="*80)
print(df.describe())

print("\n" + "="*80)
print("UNIQUE VALUES")
print("="*80)
if 'Method' in df.columns:
    print(f"Unique methods: {df['Method'].nunique()}")
    print(f"Methods: {sorted(df['Method'].unique())}")
if 'Dataset' in df.columns:
    print(f"\nUnique datasets: {df['Dataset'].nunique()}")
    print(f"Datasets: {sorted(df['Dataset'].unique())}")

# Save to a text file for review
with open(r'c:\CODE\WORKSPACE\PYTHON\NIMBLE\sensitivity_test\data_inspection.txt', 'w') as f:
    f.write("="*80 + "\n")
    f.write("SENSITIVITY TEST DATA OVERVIEW\n")
    f.write("="*80 + "\n")
    f.write(f"\nData shape: {df.shape}\n")
    f.write(f"\nColumns: {df.columns.tolist()}\n")
    f.write("\n" + "="*80 + "\n")
    f.write("ALL DATA\n")
    f.write("="*80 + "\n")
    f.write(df.to_string())

print("\nData inspection saved to: sensitivity_test/data_inspection.txt")
