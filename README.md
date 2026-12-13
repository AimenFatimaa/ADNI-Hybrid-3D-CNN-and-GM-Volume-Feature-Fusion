# ADNI Hybrid 3D CNN and GM-Volume Feature Fusion

## Overview
This repository presents an independent implementation of a hybrid deep learning framework that combines three-dimensional convolutional neural network (3D CNN) features extracted from structural MRI with regional gray matter (GM) volume features for Alzheimer's disease classification.
The framework investigates two binary classification tasks using ADNI structural MRI data:
- **AD vs. CN:** Alzheimer's disease versus cognitively normal participants.
- **sMCI vs. pMCI:** Stable mild cognitive impairment versus progressive mild cognitive impairment.
The approach combines volumetric image representations learned by a 3D CNN with region-level GM volume measurements to investigate the complementary information provided by deep and regional features.

This implementation is developed for research, experimentation, and comparative analysis, drawing on the research direction presented by Raza et al. (2024). It should not be considered an exact reproduction of the original study.

## Research Motivation

Structural MRI provides information about brain anatomy and neurodegenerative changes associated with Alzheimer's disease. Deep learning models can learn spatial representations directly from MRI volumes, while regional GM volume measurements provide anatomically localized information.

Combining these feature types offers an opportunity to investigate whether volumetric deep features and regional GM measurements provide complementary information for distinguishing diagnostic groups.

## Methodology

### 1. Input Data

The experiments use two input sources:

- Preprocessed T1-weighted structural MRI volumes stored as NumPy arrays.
- Regional GM volume measurements extracted using the Brainnetome atlas, consisting of 246 regional features per scan. It's notebook is also attached.

The MRI volumes and corresponding GM feature records are matched using scan identifiers.

### 2. MRI Preprocessing

MRI volumes are loaded from NumPy files and downsampled using interpolation before being passed to the 3D CNN.

The implementation uses a downsampling factor of 0.5 and adds a channel dimension to prepare the volumes for 3D convolutional processing.

### 3. Hybrid 3D CNN Architecture

The model contains parallel convolutional branches followed by deeper feature extraction layers.

The main components include:

- Two initial 3D convolutional branches for extracting low-level volumetric features.
- A deeper convolutional block with residual feature addition.
- Two branches formed by splitting the intermediate feature representation along the depth dimension.
- Global average pooling to obtain a compact CNN feature vector.

The resulting CNN representation is passed through a fully connected layer to obtain a 64-dimensional feature vector.

The depth-based split is an architectural operation and should not be interpreted as an explicit anatomical left- and right-hemisphere separation.

### 4. Regional GM-Volume Features

The second input branch receives 246 regional GM volume features.

These features are passed through a fully connected layer to obtain a 64-dimensional representation.

### 5. Feature Fusion and Classification

The 64-dimensional CNN representation and 64-dimensional GM-volume representation are concatenated, producing a 128-dimensional fused feature vector.

The fused representation is passed through fully connected layers to generate predictions for the two target classes.

### 6. Training

The documented AD-vs-CN implementation uses:

- Loss function: Cross-Entropy Loss
- Optimizer: Adam
- Learning rate: 0.0001
- Batch size: 2
- Training epochs: 50

The experiments are evaluated using accuracy, AUC, precision, recall, F1-score, and confusion matrices where available.

## Experimental Results

The following table presents the test results obtained from the implementations in this repository.

| Classification Task | Accuracy | AUC | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|---:|
| sMCI vs. pMCI | 0.61 | 0.60 | 0.62 | 0.30 | 0.38 |
| AD vs. CN | 0.75 | 0.739 | 0.78 | 0.64 | 0.70 |

### AD vs. CN

The AD-vs-CN experiment was evaluated on a test set of 127 scans, comprising 68 cognitively normal (CN) scans and 59 Alzheimer's disease (AD) scans.

The confusion matrix was:

| | Predicted CN | Predicted AD |
|---|---:|---:|
| Actual CN | 57 | 11 |
| Actual AD | 21 | 38 |

The test accuracy was approximately 74.80%. The reported precision, recall, and F1-score for the AD class were 0.78, 0.64, and 0.70, respectively. The ROC-AUC was 0.739.

**Evaluation note:** This experiment evaluated the final epoch's model rather than restoring the best validation checkpoint.

### sMCI vs. pMCI

The sMCI-vs-pMCI experiment investigates the classification of stable and progressive mild cognitive impairment.

The model achieved:

- Accuracy: 0.61
- AUC: 0.60
- Precision: 0.62
- Recall: 0.30
- F1-score: 0.38

These results indicate that distinguishing stable from progressive MCI remains challenging in this experiment.
## Limitations

- The experiments depend on the quality and alignment of the MRI volumes and regional GM measurements.
- GM-volume feature scaling should be considered to ensure consistent feature magnitudes during model training.
- Model selection should use the best validation checkpoint rather than automatically evaluating the final training epoch.
- Further validation and repeated evaluation are required to assess the generalizability of the results.
## Data Availability

ADNI data are subject to the Alzheimer's Disease Neuroimaging Initiative data access and usage policies. Raw MRI scans, participant-level records, and complete derived datasets are therefore not distributed in this repository.

## Reference

Raza, H. A., Ansari, S. U., Javed, K., Hanif, M., Qaisar, S. M., Haider, U., Pławiak, P., and Maab, I. (2024). A proficient approach for the classification of Alzheimer's disease using a hybridization of machine learning and deep learning. *Scientific Reports*, 14(1), 30925.
