/**
 * Implements the item-based collaborative filtering model
 */

package rec.cf.nn;

import java.util.Set;

import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;
import rec.util.Matrix;

public class ItemBasedModel extends NearestNeighbourModel {
	/**
	 * constructor - creates a new object
	 * @param predictor - the predictor
	 * @param neighbourhood - the neighbourhood 
	 * @param metric - the similarity metric
	 * @param dataset - a Dataset object
	 */
	public ItemBasedModel(Predictor predictor, Neighbourhood neighbourhood, SimilarityMetric metric, Dataset dataset) {
		super(predictor, neighbourhood, metric, dataset);
	}
	
	/**
	 * fits the item-based model - compute item similarities and construct item neighbourhoods
	 */


	public void fit() {
		// get the set of item ids
		Set<Integer> itemIds = dataset.getItemIds();
		
		// compute item similarities and store in a Matrix object
		this.similarities = new Matrix();
		
		for(int id1: itemIds) {			
			for(int id2: itemIds) {
				if(id2 < id1) {
					double sim = metric.getSimilarity(dataset.getItemTrainRatings(id1), dataset.getItemTrainRatings(id2));
					if (sim > EPSILON) { // add rank score if greater than EPSILON (EPSILON used in place of 0 to handle rounding errors)
						similarities.addValue(id1, id2, sim);
						similarities.addValue(id2, id1, sim);
					}
				}
			}
		}
		
		// construct item neighbourhoods
		neighbourhood.computeNeighbourhoods(similarities);
	}

	public Double getSimilarity(int item1, int item2) {
		return similarities.getValue(item1, item2);
	}


}
