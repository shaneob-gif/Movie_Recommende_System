/**
 * Implements the simple average predictor for item-based CF
 */

package rec.cf.nn.predictor.ib;

import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;

public class SimpleAveragePredictor implements Predictor {
	/**
	 * constructor - creates a new object
	 */
	public SimpleAveragePredictor() {
	}

	/**
	 * @returns the target user's predicted rating for the target item or null if a prediction cannot be computed
	 * @param targetUserId - the id of the target user
	 * @param targetItemId - the id of the target item
	 * @param dataset - a Dataset object
	 * @param neighbourhood - a Neighbourhood object
	 */
	public Double getPrediction(int targetUserId, int targetItemId, Dataset dataset, Neighbourhood neighbourhood) {
		double num = 0;
		int counter = 0;

		for (int itemId: dataset.getUserTrainRatings(targetUserId).keySet()) { // iterate over the target user's items
			if (neighbourhood.isNeighbour(targetItemId, itemId)) { // the current item is in the neighbourhood
				double rating = dataset.getUserTrainRatings(targetUserId).get(itemId);
				num += rating;
				counter++;
			}
		}

		// return the prediction of null if a prediction cannot be made
		return (counter > 0) ? num / counter : null;
	}

	@Override
	public Double getPrediction(int targetUserId, int targetItemId, Dataset dataset, Neighbourhood neighbourhood, SimilarityMetric metric) {
		// This method is not implemented for this predictor
		return null;
	}
}
