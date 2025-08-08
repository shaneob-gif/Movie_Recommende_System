package rec.cf.nn.predictor;

import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;

import java.util.Map;

public class DeviationFromItemMeanPredictor implements Predictor {

    public DeviationFromItemMeanPredictor() {
    }

    @Override
    public Double getPrediction(int targetUserId, int targetItemId, Dataset dataset, Neighbourhood neighbourhood) {
        // Input validation
        if (dataset == null || neighbourhood == null) {
            return null;
        }

        Map<Integer, Double> neighbours = neighbourhood.getNeighbours(targetItemId);
        if (neighbours == null || neighbours.isEmpty()) {
            return null;
        }

        Map<Integer, Double> userRatings = dataset.getUserTrainRatings(targetUserId);
        if (userRatings == null || userRatings.isEmpty()) {
            return null;
        }

        double deviation = 0.0;
        int count = 0;
        
        for (Map.Entry<Integer, Double> entry : neighbours.entrySet()) {
            int neighbourId = entry.getKey();
            Double neighbourRating = userRatings.get(neighbourId);
            
            if (neighbourRating != null) {
                double neighbourMean = dataset.getItemTrainRatingsMean(neighbourId);
                
                // Check for valid mean (not NaN or infinite)
                if (!Double.isNaN(neighbourMean) && !Double.isInfinite(neighbourMean)) {
                    deviation += neighbourRating - neighbourMean;
                    count++;
                }
            }
        }
        
        if (count == 0) {
            return null;
        }
        
        double itemMean = dataset.getItemTrainRatingsMean(targetItemId);
        
        // Check for valid item mean
        if (Double.isNaN(itemMean) || Double.isInfinite(itemMean)) {
            return null;
        }
        
        double averageDeviation = deviation / count;
        double prediction = itemMean + averageDeviation;
        
        // Validate final prediction
        if (Double.isNaN(prediction) || Double.isInfinite(prediction)) {
            return null;
        }
        
        return prediction;
    }

    @Override
    public Double getPrediction(int targetUserId, int targetItemId, Dataset dataset, Neighbourhood neighbourhood, SimilarityMetric metric) {
        // This method is not implemented for this predictor
        return null;
    }
}
