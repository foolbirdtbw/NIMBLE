import pickle as pickle
import os
import pandas as pd
import numpy as np
from sympy import root

def find_context_of_the_pkl_files():
    for root, dirs, files in os.walk('./eval_result'):
        for file in files:
            if file.endswith('.pkl'):
                file_path = os.path.join(root, file)
                with open(file_path, 'rb') as f:
                    data = pickle.load(f)
                    print(f"Contents of {file_path}: {data}")

def main(args):
    find_context_of_the_pkl_files()
