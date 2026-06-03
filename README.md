# Heart Sound Analysis

## Overview

This project analyzes heart sound recordings using Python signal processing and statistical methods.

The goal was to extract meaningful audio features from heart sound recordings and investigate whether different heart conditions show distinct acoustic patterns.

## Features Extracted

- Duration
- Mean Amplitude
- Standard Deviation of Amplitude
- Maximum Amplitude
- Signal Energy
- MFCC Features (13 coefficients with mean and standard deviation)

## Methods

### Signal Processing

- Audio loading using Librosa
- Feature extraction from WAV files
- Dataset construction using Pandas
### Statistical Analysis

- Group comparisons by heart sound category
- ANOVA testing
- Correlation analysis
- Boxplot visualization
- Correlation heatmaps

## Key Findings

- Simple amplitude-based features showed limited statistical separation between heart sound classes.
- Several extracted features were highly correlated.
- MFCC features appear more promising for distinguishing heart sound categories.

## Technologies Used

- Python
- Pandas
- NumPy
- Librosa
- SciPy
- Seaborn
- Matplotlib

## Future Work

- MFCC feature ranking
- PCA visualization
- Machine learning classification