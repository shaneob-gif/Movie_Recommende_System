/**
 * Compute the rank score between two items based on the increase in liking Y if X is liked
 */ 

package rec.np.ranker;

import rec.dataset.Item;

import java.util.Map;

public class IncConfidenceRanker implements Ranker {
	private double threshold; // an item is considered liked if its rating is >= threshold

	/**
	 * constructor - creates a new object
	 * @param threshold - the threshold for liked items
	 */
	public IncConfidenceRanker(double threshold) {
		this.threshold = threshold;
	}

	/**
	 * given item X, computes the rank score of item Y
	 * @param X - the first item 
	 * @param Y - the second item
	 * @return the rank score for item Y 
	 */
	@Override
	public double getRankScore(Item X, Item Y) {
		// compute the rank score using conf(X => Y) / conf(!X => Y)
		Map<Integer, Double> ratingsX = X.getTrainRatings();
		Map<Integer, Double> ratingsY = Y.getTrainRatings();

		threshold = 4.0;
		int suppX = 0;
		int  suppXandY = 0;
		int suppNotX = 0;
		int suppNotXandY = 0;

		for (int userId : ratingsX.keySet()) {
			double ratingX = ratingsX.get(userId);
			if (ratingX >= threshold) {
				suppX++;
				if (ratingsY.containsKey(userId) && ratingsY.get(userId) >= threshold) {
					suppXandY++;
				}
			} else {
				suppNotX++;
				if (ratingsY.containsKey(userId) && ratingsY.get(userId) >= threshold) {
					suppNotXandY++;
				}
			 }
			}


		if (suppX == 0 || suppNotX == 0 ) {
			return 0.0;
		}

		double confidence_x_y = (double) suppXandY / suppX;
		double confidenceNot_x_y = suppNotXandY/(double)suppNotX;

		if (confidenceNot_x_y == 0.0) {
			return 0.0;
		}

        return confidence_x_y/ confidenceNot_x_y;


	}
}
