package rec.cf.topn;
import rec.cf.nn.ItemBasedModel;
import rec.dataset.Dataset;
import rec.cf.topn.TopNEnsembleRecommender;
import java.util.*;
import java.util.stream.Collectors;
public class TopNRecommender {

    private final ItemBasedModel  model;
    private final Dataset dataset;
    private final double w1, w2, w3, w4, w5;
    private final double lambda;
    private final TopNEnsembleRecommender ensemble;


    public TopNRecommender(ItemBasedModel model, Dataset dataset, double w1, double w2, double w3, double w4, double w5, double lambda) {
        this.model = model;
        this.dataset = dataset;
        this.lambda = lambda ;
        this.w1 = w1;
        this.w2 = w2;
        this.w3 = w3;
        this.w4 = w4;
        this.w5 = w5;
        this.ensemble = new TopNEnsembleRecommender(model, dataset,w1, w2,w3, w4, w5);

    }

    // get all the items likes be a user where the rating is above a specified threshold

    private List <Integer> getLikedItems (int userId, double threshold) {
        Map <Integer,Double> ratings = dataset.getUserTrainRatings(userId);
        return ratings.entrySet().stream()
                .filter(e -> e.getValue() >= threshold)
                .map(Map.Entry::getKey)
                .collect(Collectors.toList());

    }

    //computer score for a candiate item based on similarity and global rating from other users

//    private double computeScore (int candidateId, List<Integer> likedItems){
//        double simSum = 0.0;
//        for (int likedId : likedItems) {
//            Double sim = model.getSimilarity(candidateId, likedId);
//            if (sim != null) simSum += sim;
//        }
//        if (!likedItems.isEmpty()) {
//            simSum /= likedItems.size();
//        }
//
//        double avgRating = dataset.getItemTrainRatingsMean(candidateId);
//        double normaliseRating  = (avgRating - 0.5) / (5.0 - 0.5); //min max normalisation
//
//        return w1 * simSum + (1 - w1) * normaliseRating;
//
//    }

    //return topn recommendatios with diversity control

//    public List <Integer> getTopNDiverse (int userId, int N){
//        List <Integer> likedItems = getLikedItems(userId, 4.0);
//
//        Set<Integer> candidates = dataset.getItemIds().stream()
//                .filter(item -> !dataset.getUserTrainRatings(userId).containsKey(item))
//                .collect(Collectors.toSet());
//
//        Map <Integer, Double> baseScores = new HashMap<>();
//        for (int c: candidates) {
//            baseScores.put(c, computeScore(c, likedItems));
//        }
//
//        List <Integer> topN = new ArrayList <>();
//        while (topN.size() < N && !candidates.isEmpty()) {
//            double bestScore = -Double.MAX_VALUE;
//            int bestItem = -1;
//
//            for (int c: candidates) {
//                double penalty = 0.0;
//                for (int selected : topN) {
//                    Double sim = model.getSimilarity(c, selected);
//                    if (sim != null) penalty += sim;
//            }
//                double adjustedScore = baseScores.get(c) - lambda * penalty;
//
//                if (adjustedScore > bestScore) {
//                    bestScore = adjustedScore;
//                    bestItem = c;
//            }
//
//        }
//
//            if (bestItem != -1) {
//            topN.add(bestItem);
//            candidates.remove(bestItem);
//            } else{
//                break;
//            }
//        }
//        return topN;
//
//    }
            // method with ensemble scoring
    public List<Integer> getTopNDiverse(int userId, int N) {
        Set<Integer> candidateItems = dataset.getItemIds();
        Map<Integer, Double> scoredCandidates = ensemble.getScoredCandidates(userId, candidateItems);

        List<Integer> selected = new ArrayList<>();
        Set<Integer> likedItems = dataset.getUserTrainRatings(userId).entrySet().stream()
                .filter(e -> e.getValue() >= 4.0)
                .map(Map.Entry::getKey)
                .collect(Collectors.toSet());

        while (selected.size() < N && !scoredCandidates.isEmpty()) {
            double bestScore = -1;
            int bestItem = -1;

            for (Map.Entry<Integer, Double> entry : scoredCandidates.entrySet()) {
                int candidate = entry.getKey();
                double score = entry.getValue();

                double diversityPenalty = 0.0;
                for (int sel : selected) {
                    Double sim = model.getSimilarity(candidate, sel);
                    if (sim != null) diversityPenalty += sim;
                }

                double finalScore = score - lambda* diversityPenalty;
                if (finalScore > bestScore) {
                    bestScore = finalScore;
                    bestItem = candidate;
                }
            }

            if (bestItem == -1) break;
            selected.add(bestItem);
            scoredCandidates.remove(bestItem);
        }

        return selected;
    }
}




