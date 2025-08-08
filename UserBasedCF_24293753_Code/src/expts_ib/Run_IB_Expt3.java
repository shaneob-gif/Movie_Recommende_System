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
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.predictor.DeviationFromItemMeanPredictor;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.nn.similarity.MeanSquaredDifferenceMetric;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;
import rec.dataset.Reader;

public class Run_IB_Expt3 {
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

		// create an array of similarity metrics
		SimilarityMetric[] metrics = {
				new CosineMetric(),
				new MeanSquaredDifferenceMetric(0.5, 5.0)
		};
		
		// calculate RMSE and coverage using different similarity metrics
		System.out.println("Metric RMSE Coverage");
		String[] labels = {"Cosine", "MSD"};
		for (int i = 0; i < metrics.length; i++) { // iterate over similarity metrics
			// configure the item-based CF model - set the predictor, neighbourhood and similarity 
			// metric and evaluate the model
			Predictor predictor = new DeviationFromItemMeanPredictor();
			Neighbourhood neighbourhood = new NearestNeighbourhood(100);
			CFModel model = new ItemBasedModel(predictor, neighbourhood, metrics[i], dataset);
			model.fit();
			CFEvaluator eval = new CFEvaluator(model, dataset, evalOption);
			Double RMSE = eval.getRMSE();
			double coverage = eval.getCoverage();	
			System.out.printf("%s %.4f %.2f%c\n", labels[i], RMSE, coverage, '%');
		}
	}
}
