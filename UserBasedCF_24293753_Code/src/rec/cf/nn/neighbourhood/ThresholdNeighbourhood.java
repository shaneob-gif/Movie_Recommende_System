package rec.cf.nn.neighbourhood;

import rec.util.Matrix;

import java.util.Set;

public class ThresholdNeighbourhood  extends Neighbourhood{

        private double  threshold;


    public ThresholdNeighbourhood(double threshold) {
        super();
        this.threshold = threshold;

    }



    @Override
    public void computeNeighbourhoods(Matrix similarities) {
        // Loop over each item
        for( int rowId: similarities.getRowIds()){
            Set<Integer> colids = similarities.getColIds(rowId);

            if(colids !=null){
                for( int colId: colids){
                    double similarity = similarities.getValue(rowId, colId);

                    if (similarity > threshold){
                        this.add(rowId,colId, similarity);
                    }
                 }
            }

        }

    }
}
