package expts_ib;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.*;

import rec.dataset.Dataset;
import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.similarity.SimilarityMetric;

public class PerItemSimilarityStdDevAnalyzer {

    public static void analyze(Dataset dataset, Neighbourhood neighbourhood, SimilarityMetric metric, String outputFile) throws IOException {
        List<Double> stdDevs = new ArrayList<>();
        Set<Integer> processedItems = new HashSet<>();

        for (int userId : dataset.getUserIds()) {
            Map<Integer, Double> valRatings = dataset.getUserValidationRatings(userId);

            for (int itemId : valRatings.keySet()) {
                // Avoid duplicate processing
                if (processedItems.contains(itemId)) continue;
                processedItems.add(itemId);

                Map<Integer, Double> neighbours = neighbourhood.getNeighbours(itemId);
                List<Double> sims = new ArrayList<>();

                for (int neighbourId : neighbours.keySet()) {
                    if (itemId != neighbourId) {
                        double sim = neighbours.get(neighbourId);
                        sims.add(sim);
                    }
                }

                if (sims.size() > 1) {
                    double mean = sims.stream().mapToDouble(Double::doubleValue).average().orElse(0.0);
                    double variance = sims.stream()
                            .mapToDouble(sim -> Math.pow(sim - mean, 2))
                            .average()
                            .orElse(0.0);
                    double stdDev = Math.sqrt(variance);
                    stdDevs.add(stdDev);
                }
            }
        }

        System.out.printf("Computed std devs for %d unique items in the validation set\n", stdDevs.size());

        // Write to CSV for histogram plotting
        BufferedWriter writer = new BufferedWriter(new FileWriter(outputFile));
        for (double std : stdDevs) {
            writer.write(String.valueOf(std));
        }
    }
}