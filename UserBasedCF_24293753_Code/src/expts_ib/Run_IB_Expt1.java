/**
 * Used to evaluate the item-based CF model.
 */

package expts_ib;

import java.io.File;

import rec.cf.CFModel;
import rec.cf.evaluator.CFEvaluator;
import rec.cf.nn.ItemBasedModel;
import rec.cf.nn.neighbourhood.NearestNeighbourhood;
import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.NonPersonalisedPredictor;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.predictor.DeviationFromItemMeanPredictor;
import rec.cf.nn.predictor.ib.SimpleAveragePredictor;
import rec.cf.nn.predictor.WeightedAveragePredictor;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;
import rec.dataset.Reader;

public class Run_IB_Expt1 {
	public static void main(String[] args) {
		////////////////////////////////////////
		// *** please do not edit this class ***
		////////////////////////////////////////
		
		// set the evaluation option to:
		// - "validation" to evaluate over validation set data
		// - "test" to evaluate over test set data
		String evalOption = "validation";
		
		// set the paths and filenames of the item file, genome scores file, train file, validation file and test file ...
		String folder = "ml-2024-2025";
		String itemFile = folder + File.separator + "movie_data.txt";
		String itemGenomeScoresFile = folder + File.separator + "movie_genome_scores.txt";
		String trainFile = folder + File.separator + "train.txt";
		String validationFile = folder + File.separator + "validation.txt";
		String testFile = folder + File.separator + "test.txt";

		// read the dataset
		Reader reader = new Reader(itemFile, itemGenomeScoresFile, trainFile, validationFile, testFile);
		Dataset dataset = reader.getDataset();
		
		// create an array of predictors
		Predictor[] predictors = {
				new NonPersonalisedPredictor(),
				new SimpleAveragePredictor(),
				new WeightedAveragePredictor(),
				new DeviationFromItemMeanPredictor()
		};

		// calculate RMSE and coverage for each predictor at different neighbourhood sizes
		System.out.println("k NP_RMSE NP_Coverage SAP_RMSE SAP_Coverage WAP_RMSE WAP_Coverage DFIM_RMSE DFIM_Coverage");
		for (int k = 10; k <= 250; k+=10) { // iterate over neighbourhood sizes
			System.out.printf("%d", k);
			for (int p = 0; p < predictors.length; p++) { // iterate over predictors
				// configure the item-based CF model - set the predictor, neighbourhood and similarity 
				// metric and evaluate the model
				Neighbourhood neighbourhood = new NearestNeighbourhood(k);
				SimilarityMetric metric = new CosineMetric();
				CFModel model = new ItemBasedModel(predictors[p], neighbourhood, metric, dataset);
				model.fit();
				CFEvaluator eval = new CFEvaluator(model, dataset, evalOption);
				Double RMSE = eval.getRMSE();
				double coverage = eval.getCoverage();			
				System.out.printf(" %.4f %.2f%c", RMSE, coverage, '%');
			}
			System.out.println();
		}
	}
}
