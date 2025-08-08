package rec.cf.nn.predictor;

import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;

import java.util.Map;

public class WeightedAveragePredictor implements Predictor {

    public WeightedAveragePredictor() {
    }

    @Override
    public Double getPrediction(int targetUserId, int targetItemId, Dataset dataset, Neighbourhood neighbourhood) {
        // Get the target user's ratings
        Map<Integer, Double> userRatings = dataset.getUserTrainRatings(targetUserId);
        if (userRatings == null || userRatings.isEmpty()) {
            return null;
        }

        double numerator = 0.0;
        double denominator = 0.0;
        int validNeighbors = 0;

        // Iterate over the user's rated items
        for (Map.Entry<Integer, Double> entry : userRatings.entrySet()) {
            int ratedItemId = entry.getKey();
            double userRating = entry.getValue();

            // Check if this rated item is a neighbor of the target item
            if (neighbourhood.isNeighbour(targetItemId, ratedItemId)) {
                // Get the similarity between target item and this rated item
                Map<Integer, Double> targetItemNeighbors = neighbourhood.getNeighbours(targetItemId);
                if (targetItemNeighbors != null && targetItemNeighbors.containsKey(ratedItemId)) {
                    double similarity = targetItemNeighbors.get(ratedItemId);
                    
                    // Only use positive similarities
                    if (similarity > 0) {
                        numerator += similarity * userRating;
                        denominator += similarity;
                        validNeighbors++;
                    }
                }
            }
        }

        // Return null if no valid neighbors found or denominator is zero
        if (validNeighbors == 0 || denominator == 0) {
            return null;
        }

        return numerator / denominator;
    }

    @Override
    public Double getPrediction(int targetUserId, int targetItemId, Dataset dataset, Neighbourhood neighbourhood, SimilarityMetric metric) {
        // This method is not implemented for this predictor
        return null;
    }
}
