package expts_ib;

import java.io.BufferedWriter;
import java.io.FileWriter;
import java.io.IOException;
import java.util.*;

import rec.dataset.Dataset;
import rec.dataset.Item;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.cf.nn.similarity.MeanSquaredDifferenceMetric;

public class SimilarityComparisonTool {

    public static void analyze(Dataset dataset, String outputFile, int sampleSize) throws IOException {
        List<Integer> itemIds = new ArrayList<>(dataset.getItemIds());
        Collections.shuffle(itemIds);

        SimilarityMetric cosine = new CosineMetric();
        SimilarityMetric msd = new MeanSquaredDifferenceMetric(0, 1); // assuming 0–1 scaled ratings

        BufferedWriter writer = new BufferedWriter(new FileWriter(outputFile));
        writer.write("item1,item2,cosine,msd\n");

        int count = 0;
        for (int i = 0; i < itemIds.size(); i++) {
            for (int j = i + 1; j < itemIds.size(); j++) {
                if (count >= sampleSize) break;

                int id1 = itemIds.get(i);
                int id2 = itemIds.get(j);

                Map<Integer, Double> ratings1 = dataset.getItemTrainRatings(id1);
                Map<Integer, Double> ratings2 = dataset.getItemTrainRatings(id2);

                double cosSim = cosine.getSimilarity(ratings1, ratings2);
                double msdSim = msd.getSimilarity(ratings1, ratings2);

                writer.write(String.format("%d,%d,%.5f,%.5f\n", id1, id2, cosSim, msdSim));
                count++;
            }
            if (count >= sampleSize) break;
        }

        writer.close();
        System.out.println("Wrote " + count + " similarity comparisons to " + outputFile);
    }
}
