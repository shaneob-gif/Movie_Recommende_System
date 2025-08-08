/**
 * Compute the rank score between two items based on item genres
 */

package rec.np.ranker;

import rec.dataset.Item;

import java.util.HashSet;
import java.util.Set;

public class GenreJaccardRanker implements Ranker {	
	/**
	 * constructor - creates a new object
	 */
	public GenreJaccardRanker() {
	}
	
	/**
	 * given item X, computes the rank score of item Y
	 * @param X - the first item 
	 * @param Y - the second item
	 * @return the rank score for item Y
	 */
	@Override
	public double getRankScore(Item X, Item  Y) {
		// compute the rank score using Jaccard index
		Set<String> genres1 = X.getGenres();
		Set<String> genres2 = Y.getGenres();

		// make new copies so originals remain
		Set <String> intersection = new HashSet<>(genres1);
		intersection.retainAll(genres2);
		int intersectionSize = intersection.size();


		Set<String> union = new HashSet<>(genres1);
		union.addAll(genres2);
		int unionSize = union.size();

		//edge case
		if (unionSize == 0) {
			return 0.0;
		}

		return (double) intersectionSize/ unionSize;



		

	}
}
