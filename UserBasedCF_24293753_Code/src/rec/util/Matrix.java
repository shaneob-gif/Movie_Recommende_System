/**
 * A class to represent a matrix.
 * 
 * Uses a hash map to store matrix elements. 
 * Each key is a row id and each value is a hash map that stores the 
 * column ids (as keys) and values (as values) for that row.
 */

package rec.util;

import java.util.HashMap;
import java.util.Map;
import java.util.Set;

public class Matrix {
	private Map<Integer,Map<Integer,Double>> matrix; // the data structure used to store matrix elements

	/**
	 * constructor - creates a new Matrix object
	 */
	public Matrix() {
		matrix = new HashMap<>();
	}

	/**
	 * adds a value to the matrix
	 * @param row - the row id
	 * @param col - the column id
	 * @param value - the value to be added
	 */
	public void addValue(int row, int col, double value) {
		if (Double.isNaN(value) || Double.isInfinite(value)) {
			throw new IllegalArgumentException("Cannot add NaN or infinite values to matrix");
		}
		
		Map<Integer,Double> map = matrix.containsKey(row) ? matrix.get(row) : new HashMap<>();
		map.put(col, value);
		matrix.put(row, map);
	}

	/**
	 * @param row - the row id
	 * @param col - the column id
	 * @return the value corresponding to (row, col) or 0 if the element is not present in the matrix
	 */
	public double getValue(int row, int col) {
		if (matrix.containsKey(row) && matrix.get(row).containsKey(col))
			return matrix.get(row).get(col);
		else
			return 0;
	}
	
	/**
	 * @param row - the row id
	 * @param col - the column id
	 * @return true if the element (row, col) is present in the matrix
	 */
	public boolean containsValue(int row, int col) {
		return matrix.containsKey(row) && matrix.get(row).containsKey(col);
	}

	/**
	 * @return the the row ids
	 */
	public Set<Integer> getRowIds() {
		return matrix.keySet();
	}

	/**
	 * @param row - the row id
	 * @return the specified row or null if the row is not present in the matrix
	 */
	public Map<Integer,Double> getRow(int row) {
		return matrix.get(row);
	}

	/**
	 * @param row - the row id
	 * @return the column ids in the specified row or null if the row is not present in the matrix
	 */
	public Set<Integer> getColIds(int row) {
		if (matrix.containsKey(row))
			return matrix.get(row).keySet();
		else
			return null;
	}

	/**
	 * @param row - the row id
	 * @return the mean of the values in the specified row or 0 if the row is not present in the matrix
	 */
	public double getRowMean(int row) {
		Set<Integer> colIds = getColIds(row);
		if (colIds == null || colIds.isEmpty())
			return 0;
		else {
			double sum = 0;
			int count = 0;
			for (int col: colIds) {
				double value = getValue(row, col);
				if (!Double.isNaN(value) && !Double.isInfinite(value)) {
					sum += value;
					count++;
				}
			}
			return (count > 0) ? sum / count : 0;
		}
	}
	
	/**
	 * @param row - the row id
	 * @return the norm of the values in the specified row or 0 if the row is not present in the matrix
	 */
	public double getRowNorm(int row) {
		Set<Integer> colIds = getColIds(row);
		if (colIds == null)
			return 0;
		else {
			double sumSq = 0;
			for (int col: colIds) {
				double value = getValue(row, col);
				if (!Double.isNaN(value) && !Double.isInfinite(value)) {
					sumSq += Math.pow(value, 2);
				}
			}
			return Math.sqrt(sumSq);
		}
	}
	
	/**
	 * @return the total number of elements in the matrix
	 */
	public int size() {
		int total = 0;
		for (Map<Integer, Double> row : matrix.values()) {
			total += row.size();
		}
		return total;
	}
	
	/**
	 * @return true if the matrix is empty
	 */
	public boolean isEmpty() {
		return matrix.isEmpty();
	}
}
