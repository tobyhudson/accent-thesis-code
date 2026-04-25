"""
Trisyllabic word prosody analysis using network models.

This script fits a coupled network model to normalized prosodic data (duration, 
intensity, F0) from trisyllabic words in Czech and Polish. The model captures 
forward and backward syllable coupling through alpha and beta parameters.

Usage:
    python trisyllables_analysis.py

Input:
    CSV files with rows = words, columns = syllable values (no header)
    Files should match pattern: *.csv in current directory

Output:
    For each CSV file:
    - Optimized alpha and beta parameters
    - Fitted model vs observed data plot
    - Error landscape visualization
"""

import numpy as np
import scipy.optimize as op
import matplotlib.pyplot as plt
import pandas as pd
import glob


def model1(alpha, beta, p0, p1, p2):
    """
    Three-syllable network with specified activation at each position.
    
    Args:
        alpha: Forward coupling strength
        beta: Backward coupling strength
        p0, p1, p2: Activation values for syllables 1, 2, 3
        
    Returns:
        Array of syllable prominence values
    """
    mat = np.array([[1, -alpha, 0], 
                    [-beta, 1, -alpha], 
                    [0, -beta, 1]])
    p = np.array([p0, p1, p2])
    return np.linalg.inv(mat) @ p


def model2(alpha, beta):
    """
    Three-syllable network with activation only at first syllable.
    
    This is the primary model used for fitting, assuming initial-syllable 
    activation propagates through the word via coupling.
    
    Args:
        alpha: Forward coupling strength
        beta: Backward coupling strength
        
    Returns:
        Array of syllable prominence values
    """
    mat = np.array([[1, -alpha, 0], 
                    [-beta, 1, -alpha], 
                    [0, -beta, 1]])
    p = np.array([1, 0, 0])
    return np.linalg.inv(mat) @ p


def model3(alpha, beta, p0, p2):
    """
    Three-syllable network with activation at first and third positions.
    
    Args:
        alpha: Forward coupling strength
        beta: Backward coupling strength
        p0, p2: Activation values for syllables 1 and 3
        
    Returns:
        Array of syllable prominence values
    """
    mat = np.array([[1, -alpha, 0], 
                    [-beta, 1, -alpha], 
                    [0, -beta, 1]])
    p = np.array([p0, 0, p2])
    return np.linalg.inv(mat) @ p


def err(x, data, model):
    """
    Calculate mean squared error between model and data.
    
    Args:
        x: Parameter vector (alpha, beta) or (alpha, beta, ...) depending on model
        data: Observed data matrix (n_words × 3)
        model: Model function to evaluate
        
    Returns:
        Mean RMS error across all words
    """
    word = np.sum((data - model(*x)) ** 2, axis=1) ** 0.5
    return np.mean(word)


def main():
    """Main analysis loop: fit model2 to all CSV files in directory."""
    
    for f in glob.glob("./*.csv"):
        print(f, ':', flush=True)
        
        # Load and normalize data
        data = np.array(pd.read_csv(f, header=None))
        data /= data.max()
        
        # Optimize alpha and beta using Nelder-Mead
        obj = op.minimize(err, np.array([0, 0]), 
                         args=(data, model2), 
                         method='Nelder-Mead')
        params = obj.x
        print(obj)
        
        # Plot results: observed vs fitted + error landscape
        plt.figure(figsize=(10, 5))
        
        # Left: Observed data (lines) and fitted model (dashed black)
        plt.subplot(1, 2, 1)
        plt.plot(data.T)
        y = model2(*params)
        plt.plot(y, 'k--', linewidth=3)
        plt.title(f'alpha={params[0]:1.3f}, beta={params[1]:1.3f}, '
                 f'MSE={err(params, data, model2):1.3f}')
        plt.xlabel('Syllable position')
        plt.ylabel('Normalized prominence')
        
        # Right: Error contour around optimum
        plt.subplot(1, 2, 2)
        nx = 100
        alpha = params[0] + np.linspace(-1, 1, nx)
        beta = params[1] + np.linspace(-1, 1, nx)
        e = np.array([[err((a, b), data, model2) for a in alpha] for b in beta])
        plt.contourf(*np.meshgrid(alpha, beta), np.log(e))
        plt.colorbar()
        plt.plot(*params, 'r*', markersize=15)
        plt.xlabel('alpha')
        plt.ylabel('beta')
        plt.title('Log(error)')
        
        plt.suptitle(f[2:-4])  # Strip ./ and .csv
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()
