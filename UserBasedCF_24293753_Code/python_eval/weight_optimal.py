import subprocess
import time
import itertools
import os
import sys
import shutil
sys.path.append(os.path.dirname(__file__)) 
from evaluate_topn import load_test_set, load_recommendations, evaluate_top_n

# Config
alphas = [ 0.95]
lambdas = [0.05]
neighbourhood_sizes = [25, 50, 75, 100, 125, 150]



test_file = "/Users/shaneobrien/Desktop/UserBasedCF_24293753_Code/ml-2024-2025/test.txt"

pred_file = "/Users/shaneobrien/Desktop/UserBasedCF_24293753_Code/results/topn_predictions.txt"


# Load test data once
test_data = load_test_set(test_file)

# Track best result
best_f1 = 0.0
best_config = None
results = []

# Try all (alpha, lambda) pairs
for alpha, lam, k in itertools.product(alphas, lambdas,neighbourhood_sizes):
    print(f"Running alpha={alpha}, lambda={lam}, neighbourhood_size={k}...")

    # Run Java class with arguments (assumes you've modified Run_TopN.java to accept these)
    subprocess.run(
    [
        "java",
        "-cp", "/Users/shaneobrien/Desktop/UserBasedCF_24293753_Code/out",
        "expts_topn.Run_TopN",
        str(k)
    ],
    cwd="/Users/shaneobrien/Desktop/UserBasedCF_24293753_Code"
)

    # Wait for the file to be written
    time.sleep(2)

    # Evaluate
    recs = load_recommendations(pred_file)
    precision, recall, f1 = evaluate_top_n(test_data, recs, N=10)

    results.append((alpha, lam,k, precision, recall, f1))

    if f1 > best_f1:
        best_f1 = f1
        best_config = (alpha, lam)
        best_file_name = best_file_name = f"../results/topn_best_predictions_alpha{alpha:.2f}_lambda{lam:.2f}_k{k}.txt"

        shutil.copy("../results/topn_predictions.txt", best_file_name)


# Print best result
print("\nBest configuration:")
print(f"Alpha: {best_config[0]}, Lambda: {best_config[1]}")
print(f"F1 Score: {best_f1:.4f}")

# Optionally print table
print("\nAll results:")
for alpha, lam,k, p, r, f1,  in results:
    print(f"α={alpha:.2f}, λ={lam:.2f}, k={k:>3} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}")
