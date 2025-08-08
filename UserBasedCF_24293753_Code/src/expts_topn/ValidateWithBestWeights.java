package expts_topn;

import rec.cf.nn.ItemBasedModel;
import rec.cf.nn.neighbourhood.NearestNeighbourhood;
import rec.cf.nn.predictor.WeightedAveragePredictor;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.topn.TopNRecommender;
import rec.dataset.Dataset;
import rec.dataset.Reader;

import java.io.File;
import java.io.IOException;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.stream.Collectors;

public class ValidateWithBestWeights {
    public static void main(String[] args) throws IOException {
        String folder = "ml-2024-2025";
        String itemFile = folder + File.separator + "movie_data.txt";
        String genomeFile = folder + File.separator + "movie_genome_scores.txt";
        String trainFile = folder + File.separator + "train.txt";
        String validationFile = folder + File.separator + "validation.txt";
        String testFile = folder + File.separator + "test.txt";

        Reader reader = new Reader(itemFile, genomeFile, trainFile, validationFile, testFile);
        Dataset dataset = reader.getDataset();

        ItemBasedModel model = new ItemBasedModel(
                new WeightedAveragePredictor(),
                new NearestNeighbourhood(100),
                new CosineMetric(),
                dataset
        );
        model.fit();

        // Optimal weights discovered
        double w1 = 0.80, w2 = 0.10, w3 = 0.00, w4 = 0.04, w5 = 0.06;
        double lambda = 0.05;
        TopNRecommender recommender = new TopNRecommender(model, dataset, w1, w2, w3, w4, w5, lambda);

        double totalP = 0.0, totalR = 0.0;
        int count = 0;

        for (int userId : dataset.getUserIds()) {
            Map<Integer, Double> userValRatings = dataset.getUserValidationRatings(userId);
            if (userValRatings == null) continue;

            Set<Integer> relevantItems = userValRatings.entrySet().stream()
                    .filter(e -> e.getValue() >= 4.0)
                    .map(Map.Entry::getKey)
                    .collect(Collectors.toSet());
            if (relevantItems.isEmpty()) continue;

            List<Integer> recs = recommender.getTopNDiverse(userId, 10);
            Set<Integer> recommended = new HashSet<>(recs);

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

        double avgP = count > 0 ? totalP / count : 0.0;
        double avgR = count > 0 ? totalR / count : 0.0;
        double f1 = (avgP + avgR > 0) ? 2 * avgP * avgR / (avgP + avgR) : 0.0;

        System.out.println("Validation Results with Best Weights:");
        System.out.println("Precision: " + String.format("%.4f", avgP));
        System.out.println("Recall: " + String.format("%.4f", avgR));
        System.out.println("F1 Score: " + String.format("%.4f", f1));
    }
}