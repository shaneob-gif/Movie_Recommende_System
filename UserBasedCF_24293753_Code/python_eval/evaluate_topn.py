from collections import defaultdict

from collections import defaultdict

# Load test set and extract relevant items (ratings >= 4.0)
def load_test_set(test_file):
    test_data = defaultdict(set)
    with open(test_file, 'r') as f:
        next(f)
        for line in f:
            user_id, item_id, rating = map(str.strip, line.strip().split(','))
            if float(rating) >= 4.0:
                test_data[int(user_id)].add(int(item_id))
    return test_data

# Load recommendations from topn_predictions.txt
def load_recommendations(predictions_file):
    predictions = {}
    with open(predictions_file, 'r') as f:
        for line in f:
            parts = list(map(int, line.strip().split()))
            user_id, items = parts[0], parts[1:]
            predictions[user_id] = items
    return predictions

# Compute Precision, Recall, F1
def evaluate_top_n(test_data, predictions, N=10):
    total_precision, total_recall, user_count = 0.0, 0.0, 0

    for user_id in predictions:
        if user_id not in test_data:
            continue

        recommended = set(predictions[user_id][:N])
        relevant = test_data[user_id]
        true_positives = recommended & relevant

        precision = len(true_positives) / N
        recall = len(true_positives) / len(relevant) if relevant else 0

        total_precision += precision
        total_recall += recall
        user_count += 1

    avg_precision = total_precision / user_count if user_count else 0
    avg_recall = total_recall / user_count if user_count else 0
    f1 = (2 * avg_precision * avg_recall / (avg_precision + avg_recall)) if (avg_precision + avg_recall) > 0 else 0

    return avg_precision, avg_recall, f1

# Main runner
if __name__ == '__main__':
    test_file_path = "../ml-2024-2025/test.txt"
    predictions_file_path = "../results/topn_predictions.txt"

    test_data = load_test_set(test_file_path)
    recommendations = load_recommendations(predictions_file_path)

    precision, recall, f1 = evaluate_top_n(test_data, recommendations, N=10)

    print(f"Precision@10: {precision:.4f}")
    print(f"Recall@10:    {recall:.4f}")
    print(f"F1 Score:     {f1:.4f}")
