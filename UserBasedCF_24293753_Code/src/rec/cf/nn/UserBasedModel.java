package rec.cf.nn;

import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;
import rec.util.Matrix;

import java.util.Set;

public class UserBasedModel  extends NearestNeighbourModel {

    /**
     * constructor - creates a new object
     *
     * @param predictor     - the predictor
     * @param neighbourhood - the neighbourhood
     * @param metric        - the similarity metric
     * @param dataset       - a Dataset object
     */
    public UserBasedModel(Predictor predictor, Neighbourhood neighbourhood, SimilarityMetric metric, Dataset dataset) {
        super(predictor, neighbourhood, metric, dataset);
    }

    @Override
    public void fit() {
        // Input validation
        if (dataset == null || metric == null) {
            throw new IllegalArgumentException("Dataset and metric cannot be null");
        }
        
        // get the set of user ids
        Set<Integer> userIds = dataset.getUserIds();
        if (userIds == null || userIds.isEmpty()) {
            throw new IllegalStateException("No users found in dataset");
        }

        // compute user similarities and store in a Matrix object
        Matrix similarities = new Matrix();

        for (int id1 : userIds) {
            for (int id2 : userIds) {
                if (id2 < id1) {
                    // Get user ratings
                    var user1Ratings = dataset.getUserTrainRatings(id1);
                    var user2Ratings = dataset.getUserTrainRatings(id2);
                    
                    // Skip if either user has no ratings
                    if (user1Ratings == null || user2Ratings == null || 
                        user1Ratings.isEmpty() || user2Ratings.isEmpty()) {
                        continue;
                    }
                    
                    double sim = metric.getSimilarity(user1Ratings, user2Ratings);
                    if (sim > EPSILON) { // add similarity if greater than EPSILON (EPSILON used in place of 0 to handle rounding errors)
                        similarities.addValue(id1, id2, sim);
                        similarities.addValue(id2, id1, sim);
                    }
                }
            }
        }

        neighbourhood.computeNeighbourhoods(similarities);
    }
}
