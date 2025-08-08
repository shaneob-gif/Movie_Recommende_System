import rec.cf.nn.predictor.WeightedAveragePredictor;
import rec.cf.nn.neighbourhood.NearestNeighbourhood;
import rec.cf.nn.similarity.CosineMetric;
import rec.dataset.Dataset;
import rec.dataset.Reader;
import java.io.File;

/**
 * Simple test to verify the WeightedAveragePredictor fix
 */
public class test_weighted_average_fix {
    public static void main(String[] args) {
        // Set up paths
        String folder = "ml-2024-2025";
        String itemFile = folder + File.separator + "movie_data.txt";
        String itemGenomeScoresFile = folder + File.separator + "movie_genome_scores.txt";
        String trainFile = folder + File.separator + "train.txt";
        String validationFile = folder + File.separator + "validation.txt";
        String testFile = folder + File.separator + "test.txt";

        try {
            // Read the dataset
            Reader reader = new Reader(itemFile, itemGenomeScoresFile, trainFile, validationFile, testFile);
            Dataset dataset = reader.getDataset();

            // Test the fixed WeightedAveragePredictor
            WeightedAveragePredictor predictor = new WeightedAveragePredictor();
            NearestNeighbourhood neighbourhood = new NearestNeighbourhood(10);
            CosineMetric metric = new CosineMetric();

            // Get a sample user and item
            int testUserId = dataset.getUserIds().iterator().next();
            int testItemId = dataset.getItemIds().iterator().next();

            System.out.println("Testing WeightedAveragePredictor fix:");
            System.out.println("Test User ID: " + testUserId);
            System.out.println("Test Item ID: " + testItemId);

            // Test prediction
            Double prediction = predictor.getPrediction(testUserId, testItemId, dataset, neighbourhood);
            
            if (prediction != null) {
                System.out.println("Prediction successful: " + prediction);
            } else {
                System.out.println("No prediction possible (this is normal for some user-item pairs)");
            }

            System.out.println("WeightedAveragePredictor fix test completed successfully!");

        } catch (Exception e) {
            System.err.println("Error during test: " + e.getMessage());
            e.printStackTrace();
        }
    }
} 