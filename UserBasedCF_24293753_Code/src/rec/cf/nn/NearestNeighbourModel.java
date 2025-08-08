/**
 * An abstract class to implement a nearest neighbour collaborative filtering model
 */

package rec.cf.nn;


import rec.util.Matrix;
import rec.cf.CFModel;
import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;

public abstract class NearestNeighbourModel implements CFModel {
	protected static final double EPSILON = 1e-12;
	
	private Predictor predictor; // the predictor
	protected Neighbourhood neighbourhood; // the neighbourhood
	protected SimilarityMetric metric; // the similarity metric
	protected Dataset dataset; // Dataset object
	protected Matrix similarities;


	/**
	 * constructor - creates a new object
	 * @param predictor - the predictor
	 * @param neighbourhood - the neighbourhood 
	 * @param metric - the similarity metric
	 * @param dataset - a Dataset object
	 */
	public NearestNeighbourModel(Predictor predictor, Neighbourhood neighbourhood, SimilarityMetric metric, Dataset dataset) {
		this.predictor = predictor;
		this.neighbourhood = neighbourhood;
		this.metric = metric;
		this.dataset = dataset;
	}

	/**
	 * @returns the target user's predicted rating for the target item or null if a prediction cannot be computed
	 * @param targetUserId - the id of the target user
	 * @param targetItemId - the id of the target item
	 */
	public Double getPrediction(int targetUserId, int targetItemId) {
		return predictor.getPrediction(targetUserId, targetItemId, dataset, neighbourhood);
	}
}
