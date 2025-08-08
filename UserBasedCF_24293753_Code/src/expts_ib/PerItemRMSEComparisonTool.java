package expts_ib;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.*;

import rec.cf.CFModel;
import rec.cf.nn.ItemBasedModel;
import rec.cf.nn.neighbourhood.NearestNeighbourhood;
import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.DeviationFromItemMeanPredictor;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.nn.similarity.MeanSquaredDifferenceMetric;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;

public class PerItemRMSEComparisonTool {

    public static void analyze(Dataset dataset, String outputFile) throws IOException {
        // Set up both models
        Predictor predictor = new DeviationFromItemMeanPredictor();

        Neighbourhood neighbourhoodCosine = new NearestNeighbourhood(100);
        Neighbourhood neighbourhoodMSD = new NearestNeighbourhood(100);

        SimilarityMetric cosine = new CosineMetric();
        SimilarityMetric msd = new MeanSquaredDifferenceMetric(0, 1);

        CFModel modelCosine = new ItemBasedModel(predictor, neighbourhoodCosine, cosine, dataset);
        CFModel modelMSD = new ItemBasedModel(predictor, neighbourhoodMSD, msd, dataset);


        modelCosine.fit();
        modelMSD.fit();

        BufferedWriter writer = new BufferedWriter(new FileWriter(outputFile));
        writer.write("itemId,cosineSquaredError,msdSquaredError\n");

        for (int userId : dataset.getUserIds()) {
            Map<Integer, Double> testRatings = dataset.getUserTestRatings(userId);

            for (Map.Entry<Integer, Double> entry : testRatings.entrySet()) {
                int itemId = entry.getKey();
                double actual = entry.getValue();

                Double cosPred = modelCosine.getPrediction(userId, itemId);
                Double msdPred = modelMSD.getPrediction(userId, itemId);

                String line = itemId + ",";

                if (cosPred != null)
                    line += Math.pow(actual - cosPred, 2) + ",";
                else
                    line += ",";

                if (msdPred != null)
                    line += Math.pow(actual - msdPred, 2);
                else
                    line += "";

                writer.write(line + "\n");
            }
        }

        writer.close();
        System.out.println("Saved per-item RMSE comparison to " + outputFile);
    }
}
