package expts_topn;

import rec.cf.nn.ItemBasedModel;
import rec.cf.nn.neighbourhood.NearestNeighbourhood;
import rec.cf.nn.predictor.WeightedAveragePredictor;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.topn.TopNRecommender;
import rec.dataset.Dataset;
import rec.dataset.Reader;

import java.io.*;
import java.util.*;
import java.util.stream.Collectors;

public class TestPredictedRatings {

    public static void main(String[] args) throws IOException {
        String folder = "ml-2024-2025";
        String itemFile = folder + File.separator + "movie_data.txt";
        String genomeFile = folder + File.separator + "movie_genome_scores.txt";
        String trainFile = folder + File.separator + "train.txt";
        String validationFile = folder + File.separator + "validation.txt";
        String testFile = folder + File.separator + "test.txt";

        // Load dataset
        Reader reader = new Reader(itemFile, genomeFile, trainFile, validationFile, testFile);
        Dataset dataset = reader.getDataset();

        // Train model
        ItemBasedModel model = new ItemBasedModel(
                new WeightedAveragePredictor(),
                new NearestNeighbourhood(100),
                new CosineMetric(),
                dataset
        );
        model.fit();

        // Use best weights we discovered
        double w1 = 0.80, w2 = 0.10, w3 = 0.00, w4 = 0.04, w5 = 0.06;
        double lambda = 0.05;

        TopNRecommender recommender = new TopNRecommender(model, dataset, w1, w2, w3, w4, w5, lambda);

        // Evaluate on test set
        double totalP = 0.0, totalR = 0.0;
        int count = 0;

        for (int userId : dataset.getUserIds()) {
            // Get relevant items for this user from test data (ratings >= 4.0)
            Map<Integer, Double> userTestRatings = dataset.getUserTestRatings(userId);
            if (userTestRatings == null) continue;
            
            Set<Integer> relevantItems = userTestRatings.entrySet().stream()
                    .filter(entry -> entry.getValue() >= 4.0)
                    .map(Map.Entry::getKey)
                    .collect(Collectors.toSet());
            
            if (relevantItems.isEmpty()) continue;

            // Get recommendations
            List<Integer> recs = recommender.getTopNDiverse(userId, 10);
            Set<Integer> recommended = new HashSet<>(recs);

            // Calculate precision and recall
            int tp = 0;
            for (int item : recommended) {
                if (relevantItems.contains(item)) tp++;
            }

            double precision = tp / 10.0;
            double recall = tp / (double) relevantItems.size();

            totalP += precision;
            totalR += recall;
            count++;
        }

        double avgP = totalP / count;
        double avgR = totalR / count;
        double f1 = (avgP + avgR > 0) ? 2 * avgP * avgR / (avgP + avgR) : 0;

        System.out.println("Results with Best Weights:");
        System.out.println("Precision: " + String.format("%.4f", avgP));
        System.out.println("Recall: " + String.format("%.4f", avgR));
        System.out.println("F1 Score: " + String.format("%.4f", f1));
    }
} 