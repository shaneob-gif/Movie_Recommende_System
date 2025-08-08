package expts_ib;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.*;

import rec.cf.CFModel;
import rec.cf.nn.ItemBasedModel;
import rec.cf.nn.neighbourhood.ThresholdNeighbourhood;
import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.predictor.DeviationFromItemMeanPredictor;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;

public class ThresholdAnalysisTool {

    public static void analyze(Dataset dataset, String outputFile) throws IOException {
        List<Double> thresholds = Arrays.asList(0.0, 0.1, 0.3, 0.5, 0.7);
        BufferedWriter writer = new BufferedWriter(new FileWriter(outputFile));
        writer.write("threshold,itemId,numNeighbours,squaredError\n");

        for (double threshold : thresholds) {
            System.out.printf("Analyzing threshold %.2f...\n", threshold);

            // Set up model
            SimilarityMetric metric = new CosineMetric();
            Neighbourhood neighbourhood = new ThresholdNeighbourhood(threshold);
            Predictor predictor = new DeviationFromItemMeanPredictor();
            CFModel model = new ItemBasedModel(predictor, neighbourhood, metric, dataset);
            model.fit();

            // Predict on test set
            for (int userId : dataset.getUserIds()) {
                Map<Integer, Double> testRatings = dataset.getUserTestRatings(userId);

                for (Map.Entry<Integer, Double> entry : testRatings.entrySet()) {
                    int itemId = entry.getKey();
                    double actual = entry.getValue();

                    Map<Integer, Double> neighbourMap = neighbourhood.getNeighbours(itemId);
                    int numNeighbours = (neighbourMap != null) ? neighbourMap.size() : 0;


                    Double prediction = model.getPrediction(userId, itemId);
                    if (prediction != null) {
                        double squaredError = Math.pow(actual - prediction, 2);
                        writer.write(String.format("%.2f,%d,%d,%.5f\n", threshold, itemId, numNeighbours, squaredError));
                    } else {
                        writer.write(String.format("%.2f,%d,%d,\n", threshold, itemId, numNeighbours));
                    }
                }
            }
        }

        writer.close();
        System.out.println("Analysis complete. Results saved to " + outputFile);
    }
}


