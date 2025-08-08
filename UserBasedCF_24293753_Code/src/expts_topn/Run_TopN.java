
package expts_topn;

import rec.cf.nn.ItemBasedModel;
import rec.cf.nn.neighbourhood.NearestNeighbourhood;
import rec.cf.nn.predictor.WeightedAveragePredictor;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.topn.TopNEnsembleRecommender;
import rec.cf.topn.TopNRecommender;
import rec.dataset.Dataset;
import rec.dataset.Reader;

import java.io.*;
import java.util.*;
import java.util.stream.Collectors;

public class Run_TopN {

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

        Map<Integer, Set<Integer>> testSet = loadTestSet(testFile);

        FileWriter fw = new FileWriter("results/grid_search_results.csv");
        BufferedWriter bw = new BufferedWriter(fw);
        bw.write("w1,w2,w3,w4,w5,precision,recall,f1\n");

        double lambda = 0.05;
        
        // Grid search for weights
        double step = 0.1;
        for (double w1 = 0.0; w1 <= 1.0; w1 += step) {
            for (double w2 = 0.0; w2 <= 1.0 - w1; w2 += step) {
                for (double w3 = 0.0; w3 <= 1.0 - w1 - w2; w3 += step) {
                    for (double w4 = 0.0; w4 <= 1.0 - w1 - w2 - w3; w4 += step) {
                        double w5 = 1.0 - w1 - w2 - w3 - w4;
                        if (w5 < 0 || w5 > 1.0) continue;

                        TopNRecommender recommender = new TopNRecommender(model, dataset, w1, w2, w3, w4, w5, lambda);

                    double totalP = 0.0, totalR = 0.0;
                    int count = 0;

                    for (int userId : dataset.getUserIds()) {
                        if (!testSet.containsKey(userId)) continue;

                        Set<Integer> relevant = testSet.get(userId);
                        List<Integer> recs = recommender.getTopNDiverse(userId, 10);
                        Set<Integer> recommended = new HashSet<>(recs);

                        int tp = 0;
                        for (int item : recommended) {
                            if (relevant.contains(item)) tp++;
                        }

                        double precision = tp / 10.0;
                        double recall = tp / (double) relevant.size();

                        totalP += precision;
                        totalR += recall;
                        count++;
                    }

                    double avgP = totalP / count;
                    double avgR = totalR / count;
                    double f1 = (avgP + avgR > 0) ? 2 * avgP * avgR / (avgP + avgR) : 0;

                    System.out.printf("w1=%.2f, w2=%.2f, w3=%.2f, w4=%.2f, w5=%.2f -> P=%.4f, R=%.4f, F1=%.4f\n",
                            w1, w2, w3, w4, w5, avgP, avgR, f1);

                    bw.write(String.format("%.2f,%.2f,%.2f,%.2f,%.2f,%.4f,%.4f,%.4f\n",
                            w1, w2, w3, w4, w5, avgP, avgR, f1));
                }
            }
        }
    }


        bw.close();
        System.out.println("Grid search complete. Results saved to results/grid_search_results.csv");
    }

    private static Map<Integer, Set<Integer>> loadTestSet(String testFile) throws IOException {
        Map<Integer, Set<Integer>> testData = new HashMap<>();
        BufferedReader br = new BufferedReader(new FileReader(testFile));
        String line;
        br.readLine(); // skip header
        while ((line = br.readLine()) != null) {
            String[] parts = line.split(",");
            int userId = Integer.parseInt(parts[0].trim());
            int itemId = Integer.parseInt(parts[1].trim());
            double rating = Double.parseDouble(parts[2].trim());
            if (rating >= 4.0) {
                testData.computeIfAbsent(userId, k -> new HashSet<>()).add(itemId);
            }
        }
        return testData;
    }
}

