package rec.cf.nn.predictor.ub;

import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;

import java.util.Map;

public class DeviationFromUserMeanPredictor implements Predictor {

    public DeviationFromUserMeanPredictor() {}

    @Override
    public Double getPrediction(int targetUserId, int targetItemId,
                                Dataset dataset,
                                Neighbourhood neighbourhood,
                                SimilarityMetric metric) {

        Double userMean = dataset.getUserTrainRatingsMean(targetUserId);
        if (userMean == null || Double.isNaN(userMean)) {
            return null;
        }

        Map<Integer, Double> neighbours = neighbourhood.getNeighbours(targetUserId);
        if (neighbours == null || neighbours.isEmpty()) {
            return null;
        }

        double numerator = 0.0;
        double denominator = 0.0;

        for (Map.Entry<Integer, Double> entry : neighbours.entrySet()) {
            int neighbourId = entry.getKey();
            double similarity = entry.getValue();

            Map<Integer, Double> neighbourRatings = dataset.getUserTrainRatings(neighbourId);
            if (neighbourRatings == null || !neighbourRatings.containsKey(targetItemId)) {
                continue;
            }

            Double neighbourMean = dataset.getUserTrainRatingsMean(neighbourId);
            if (neighbourMean == null || Double.isNaN(neighbourMean)) {
                continue;
            }

            double rating = neighbourRatings.get(targetItemId);
            double deviation = rating - neighbourMean;

            numerator += similarity * deviation;
            denominator += Math.abs(similarity);
        }

        if (denominator == 0.0) {
            return null;
        }

        return userMean + (numerator / denominator);
    }

    // Fallback for framework compatibility
    @Override
    public Double getPrediction(int targetUserId, int targetItemId,
                                Dataset dataset,
                                Neighbourhood neighbourhood) {
        return getPrediction(targetUserId, targetItemId, dataset, neighbourhood, null);
    }
}
