/**
 * Computes the Mean Squared Difference similarity between two users (user-based CF) or
 * two items (item-based CF).
 */

package rec.cf.nn.similarity;

import java.util.HashSet;
import java.util.Map;
import java.util.Set;

public class MeanSquaredDifferenceMetric implements SimilarityMetric {

    private double minRating;
    private double maxRating;
    private double ratingRange;
    
    /**
     * constructor - creates a new object
     * @param minRating - the minimum possible rating value
     * @param maxRating - the maximum possible rating value
     */
    public MeanSquaredDifferenceMetric(double minRating, double maxRating) {
        this.minRating = minRating;
        this.maxRating = maxRating;
        this.ratingRange = maxRating - minRating;
    }

    /**
     * @returns the similarity between two users or items
     * @param m1 - a HashMap containing user or item ratings
     * @param m2 - a HashMap containing user or item ratings
     */
    public double getSimilarity(Map<Integer,Double> m1, Map<Integer,Double> m2) {
        // get the common ids
        Set<Integer> commonIds = new HashSet<>();
        for (int id: m1.keySet()) {
            if (m2.containsKey(id)) {
                commonIds.add(id);
            }
        }
        if (commonIds.size() == 0) {
            return 0;   // if there is no overlap of the Maps there is no similarity
        }

        double sumSquaredDiffs = 0;
        for (int id: commonIds) {
            double diff = m1.get(id) - m2.get(id);
            // Normalize the difference by the rating range
            double normalizedDiff = diff / ratingRange;
            sumSquaredDiffs += normalizedDiff * normalizedDiff;
        }

        double meanSquaredDiffs = sumSquaredDiffs / commonIds.size();
        // Convert to similarity (1 / (1 + meanSquaredDiffs))
        return 1.0 / (1.0 + meanSquaredDiffs);
    }
}
