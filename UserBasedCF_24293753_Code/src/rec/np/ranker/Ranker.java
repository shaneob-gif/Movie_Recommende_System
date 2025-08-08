/**
 * An interface to compute the rank score for items.
 * For example, given item X, the rank score of item Y is calculated.
 * Recommendations for item X are ranked based on this score.
 */

package rec.np.ranker;

import rec.dataset.Item;

public interface Ranker {
	/**
	 * given item X, computes the rank score of item Y
	 * @param X - the first item 
	 * @param Y - the second item
	 * @return the rank score for item Y
	 */
	public double getRankScore(Item X, Item Y);
}
