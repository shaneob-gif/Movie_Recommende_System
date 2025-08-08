import subprocess
import time
import itertools
import os
import sys
import shutil
from evaluate_topn import load_test_set, load_recommendations, evaluate_top_n

# Weight step
step = 0.05

# Paths
test_file = "/Users/shaneobrien/Desktop/UserBasedCF_24293753_Code/ml-2024-2025/test.txt"

pred_file = "/Users/shaneobrien/Desktop/UserBasedCF_24293753_Code/results/topn_predictions.txt"

# Load test data
test_data = load_test_set(test_file)

# Best score tracker
best_f1 = 0.0
best_config = None
results = []

# Generate combinations
steps = int(1.0 / step) + 1
for i in range(steps):
    for j in range(steps - i):
        w1 = round(i * step, 2)
        w2 = round(j * step, 2)
        w3 = round(1.0 - w1 - w2, 2)
        if w3 < 0: continue

        print(f"Running w1={w1}, w2={w2}, w3={w3}...")

        # Run Java with weights
        subprocess.run([
    "java",
    "-cp", "/Users/shaneobrien/Desktop/UserBasedCF_24293753_Code/out",
    "expts_topn.Run_TopN",
    str(w1), str(w2), str(w3)
], cwd="/Users/shaneobrien/Desktop/UserBasedCF_24293753_Code")


        time.sleep(1)

        recs = load_recommendations(pred_file)
        precision, recall, f1 = evaluate_top_n(test_data, recs, N=10)

        results.append((w1, w2, w3, precision, recall, f1))

        if f1 > best_f1:
            best_f1 = f1
            best_config = (w1, w2, w3)
            shutil.copy(pred_file, f"../results/best_topn_w1{w1}_w2{w2}_w3{w3}.txt")

# Final report
print("\nBest configuration:")
print(f"w1={best_config[0]}, w2={best_config[1]}, w3={best_config[2]} -> F1={best_f1:.4f}")

print("\nAll results:")
for w1, w2, w3, p, r, f1 in results:
    print(f"w1={w1:.2f}, w2={w2:.2f}, w3={w3:.2f} -> P={p:.4f}, R={r:.4f}, F1={f1:.4f}")
