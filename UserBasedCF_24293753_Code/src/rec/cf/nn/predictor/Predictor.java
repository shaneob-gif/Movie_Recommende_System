/**
 * An interface to compute predictions using a nearest neighbour collaborative 
 * filtering model.
 */

package rec.cf.nn.predictor;

import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;

public interface Predictor {
	/**
	 * Computes a prediction for a target user-item pair using the given dataset and neighbourhood.
	 * 
	 * @param targetUserId - the id of the target user
	 * @param targetItemId - the id of the target item
	 * @param dataset - a Dataset object containing training data
	 * @param neighbourhood - a Neighbourhood object containing computed neighborhoods
	 * @return the predicted rating for the target user-item pair, or null if a prediction cannot be computed
	 */
	public Double getPrediction(int targetUserId, int targetItemId, Dataset dataset, Neighbourhood neighbourhood);

	/**
	 * Computes a prediction for a target user-item pair using the given dataset, neighbourhood, and similarity metric.
	 * This method provides additional flexibility for predictors that need direct access to the similarity metric.
	 * 
	 * @param targetUserId - the id of the target user
	 * @param targetItemId - the id of the target item
	 * @param dataset - a Dataset object containing training data
	 * @param neighbourhood - a Neighbourhood object containing computed neighborhoods
	 * @param metric - a SimilarityMetric object for computing similarities
	 * @return the predicted rating for the target user-item pair, or null if a prediction cannot be computed
	 */
	Double getPrediction(int targetUserId, int targetItemId, Dataset dataset, Neighbourhood neighbourhood, SimilarityMetric metric);
}
