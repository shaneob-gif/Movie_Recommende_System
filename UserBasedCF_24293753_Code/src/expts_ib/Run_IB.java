package expts_ib;

import java.io.File;
import java.io.IOException;

import rec.cf.CFModel;
import rec.cf.evaluator.CFEvaluator;
import rec.cf.nn.ItemBasedModel;
import rec.cf.nn.neighbourhood.NearestNeighbourhood;
import rec.cf.nn.neighbourhood.Neighbourhood;
import rec.cf.nn.predictor.Predictor;
import rec.cf.nn.predictor.ib.SimpleAveragePredictor;
import rec.cf.nn.similarity.CosineMetric;
import rec.cf.nn.similarity.SimilarityMetric;
import rec.dataset.Dataset;
import rec.dataset.Reader;
import expts_ib.SimilarityComparisonTool;
import expts_ib.PerItemRMSEComparisonTool;


public class Run_IB {
	public static void main(String[] args) {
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

		// configure the item-based CF model - set the predictor, neighbourhood and similarity 
		// metric...
		SimilarityMetric metric = new CosineMetric();
		Neighbourhood neighbourhood = new NearestNeighbourhood(100);
		Predictor predictor = new SimpleAveragePredictor();
		
		// create the model
		CFModel model = new ItemBasedModel(predictor, neighbourhood, metric, dataset);
		model.fit();

		try {
			ThresholdAnalysisTool.analyze(dataset, "results/threshold_analysis.csv");
		} catch (IOException e) {
			e.printStackTrace();
		}

		try {
			// Similarity comparison for 1000 item pairs
			SimilarityComparisonTool.analyze(dataset, "results/similarity_distribution.csv", 1000);

			// Per-item RMSE comparison using Cosine and MSD
			PerItemRMSEComparisonTool.analyze(dataset, "results/per_item_rmse_comparison.csv");
		} catch (IOException e) {
			e.printStackTrace();
		}


		// evaluate the model
		CFEvaluator eval = new CFEvaluator(model, dataset, evalOption);
		eval.writeResults("results/predictions.txt");
		Double RMSE = eval.getRMSE();
		double coverage = eval.getCoverage();	
		System.out.printf("RMSE: %.4f\n", RMSE);
		System.out.printf("Coverage: %.2f%c\n", coverage, '%');
	}
}
