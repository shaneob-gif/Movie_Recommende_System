/**
 * Compute the rank score between two items based on item ratings
 */ 

package rec.np.ranker;

import rec.dataset.Item;

import java.util.HashSet;
import java.util.Map;
import java.util.Set;

public class RatingPearsonRanker implements Ranker {
	/**
	 * constructor - creates a new object
	 */
	public RatingPearsonRanker() {
	}

	/**
	 * given item X, computes the rank score of item Y
	 *
	 * @param X - the first item
	 * @param Y - the second item
	 * @return the rank score for item Y
	 */
	@Override
	public double getRankScore(Item X, Item Y) {
		// compute the rank score using Pearson Correlation
		Map<Integer, Double> ratingX = X.getTrainRatings();
		Map<Integer, Double> ratingY = Y.getTrainRatings();

		Set<Integer> intersection = new HashSet<Integer>(ratingX.keySet());
		intersection.retainAll(ratingY.keySet());

		if (intersection.isEmpty()) {
			return 0;
		}

		double sumX = 0, sumY = 0;
		for (int userId : intersection) {
			sumX += ratingX.get(userId);
			sumY += ratingY.get(userId);
		}
		double meanX = sumX / intersection.size();
		double meanY = sumY / intersection.size();

		double numerator = 0;
		double denomX = 0;
		double denomY = 0;
		for (int userId : intersection) {
			double diffX = ratingX.get(userId) - meanX;
			double diffY = ratingY.get(userId) - meanY;

			numerator += diffX * diffY;
			denomX += diffX * diffX;
			denomY += diffY * diffY;

		}

		if (numerator == 0 || denomX == 0 || denomY == 0) {
			return 0;
		}

		double result = numerator / (Math.sqrt(denomX) * Math.sqrt(denomY));

		//weighting
		int n = intersection.size();
		int nx = ratingX.size();
		int ny = ratingY.size();
		double weighting = (double) n / (nx + ny - n);

		return result * weighting;


	}
}