package rec.cf.topn;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.nn.ItemBasedModel;
import rec.dataset.Dataset;
import java.util.stream.Collectors;
import rec.np.ranker.GenreJaccardRanker;
import java.util.*;

public class TopNEnsembleRecommender {
    private final ItemBasedModel model;
    private final Dataset dataset;
    private final double w1, w2, w3, w4, w5; // similarity, global rating, predicted, genome, genre
    private final GenreJaccardRanker ranker;
    private final double likedItemThreshold;

    // Weights for similarity, global rating, predicted rating

    public TopNEnsembleRecommender(ItemBasedModel model, Dataset dataset, double w1, double w2, double w3, double w4, double w5) {
        this(model, dataset, w1, w2, w3, w4, w5, 4.0);
    }

    public TopNEnsembleRecommender(ItemBasedModel model, Dataset dataset, double w1, double w2, double w3, double w4, double w5, double likedItemThreshold) {
        this.model = model;
        this.dataset = dataset;
        this.w1 = w1;
        this.w2 = w2;
        this.w3 = w3;
        this.w4 = w4;
        this.w5 = w5;
        this.likedItemThreshold = likedItemThreshold;
        this.ranker = new GenreJaccardRanker();
    }

    public double getEnsembleScore(int userId, int itemId) {
        double similarityScore = computeSimilarityScore(userId, itemId);
        double globalRating = dataset.getItemTrainRatingsMean(itemId) / 5.0;
        //  Predicted rating component (redundant with similarity score)
        // Double predicted = model.getPrediction(userId, itemId);
        // if (predicted == null)  {
        //     predicted = dataset.getItemTrainRatingsMean(itemId);
        // };
        // // Normalize predicted rating from 1-5 scale to 0-1 scale
        // double normalizedPredicted = (predicted - 1.0) / 4.0;

        double [] targetGenome = dataset.getItem(itemId).getGenomeScores();
        Set <Integer> likedItems = dataset.getUserTrainRatings(userId).entrySet().stream()
                .filter(e -> e.getValue() >= likedItemThreshold)
                .map(Map.Entry::getKey)
                .collect(Collectors.toSet());

        double totalContentSim = 0.0;
        int count = 0;
        for (int likedId : likedItems) {
            double[] likedGenome = dataset.getItem(likedId).getGenomeScores();
            totalContentSim += CosineMetric.cosineSimilarity(targetGenome, likedGenome);
            count++;
        }

        double avgContentSim = count > 0 ? totalContentSim / count : 0.0;
        double genreScore = computeGenreSimilarity(userId, itemId);

        // COMMENTED OUT: w3 * normalizedPredicted (redundant component)
        return w1 * similarityScore + w2 * globalRating + w4 * avgContentSim + w5 * genreScore;
    }

    public double computeSimilarityScore(int userId, int targetItemId) {
        Set<Integer> likedItems = dataset.getUserTrainRatings(userId).entrySet().stream()
                .filter(entry -> entry.getValue() >= likedItemThreshold)
                .map(Map.Entry::getKey)
                .collect(Collectors.toSet());

        if (likedItems.isEmpty()) return 0.0;

        double weightedSimSum = 0.0;
        double weightSum = 0.0;

        for (Map.Entry<Integer, Double> entry : dataset.getUserTrainRatings(userId).entrySet()) {
            int likedItem = entry.getKey();
            double rating = entry.getValue();
            if (rating >= likedItemThreshold) {
                Double sim = model.getSimilarity(targetItemId, likedItem);
                if (sim != null) {
                    weightedSimSum += sim * rating;
                    weightSum += rating;
                }
            }
        }

        return weightSum > 0 ? weightedSimSum / weightSum : 0.0;
    }

    public double computeGenreSimilarity(int userId, int targetItemId) {
        Set<String> targetGenres = dataset.getItem(targetItemId).getGenres();
        Set<Integer> likedItems = dataset.getUserTrainRatings(userId).entrySet().stream()
                .filter(entry -> entry.getValue() >= likedItemThreshold)
                .map(Map.Entry::getKey)
                .collect(Collectors.toSet());

        if (likedItems.isEmpty()) return 0.0;

        double totalGenreSim = 0.0;
        int count = 0;

        for (int likedItemId : likedItems) {
            Set<String> likedGenres = dataset.getItem(likedItemId).getGenres();
            
            // Compute Jaccard similarity between genre sets
            Set<String> intersection = new HashSet<>(targetGenres);
            intersection.retainAll(likedGenres);
            
            Set<String> union = new HashSet<>(targetGenres);
            union.addAll(likedGenres);
            
            double jaccard = union.isEmpty() ? 0.0 : (double) intersection.size() / union.size();
            totalGenreSim += jaccard;
            count++;
        }

        return count > 0 ? totalGenreSim / count : 0.0;
    }

    public double computeYearSimilarity(int userId, int targetItemId) {
        int targetYear = dataset.getItem(targetItemId).getYear();
        Set<Integer> likedItems = dataset.getUserTrainRatings(userId).entrySet().stream()
                .filter(entry -> entry.getValue() >= likedItemThreshold)
                .map(Map.Entry::getKey)
                .collect(Collectors.toSet());

        if (likedItems.isEmpty()) return 0.0;

        double totalYearSim = 0.0;
        int count = 0;

        for (int likedItemId : likedItems) {
            int likedYear = dataset.getItem(likedItemId).getYear();
            // Normalized year similarity (closer years = higher similarity)
            double yearDiff = Math.abs(targetYear - likedYear);
            double yearSim = 1.0 / (1.0 + yearDiff / 10.0); // Normalize by decade
            totalYearSim += yearSim;
            count++;
        }

        return count > 0 ? totalYearSim / count : 0.0;
    }

    public Map<Integer, Double> getScoredCandidates(int userId, Set<Integer> candidateItems) {
        Map<Integer, Double> scores = new HashMap<>();
        for (int itemId : candidateItems) {
            if (!dataset.getUserTrainRatings(userId).containsKey(itemId)) {
                double score = getEnsembleScore(userId, itemId);
                scores.put(itemId, score);
            }
        }
        return scores;
    }
}
