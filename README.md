# Customer Segmentation Using K-Means Clustering

## Overview

This project performs customer segmentation using the K-Means clustering algorithm.  
The goal is to group customers based on demographic and spending behavior to better understand customer patterns.

The project is implemented in a Jupyter Notebook using Python and scikit-learn.

---

## Technologies Used

- Python
- Jupyter Notebook
- pandas
- NumPy
- matplotlib
- scikit-learn

---

## Project Workflow

### 1. Import Libraries

The notebook imports libraries required for:

- Data manipulation
- Numerical operations
- Data visualization
- Clustering

```python
import random
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs
import pandas as pd
```

---

### 2. Load Dataset

The customer dataset is loaded using pandas.

```python
customer_df = pd.read_csv("1632560262896716.csv")
```

The dataset contains customer information such as:

- Gender
- Age
- Annual Income
- Spending Score

---

### 3. Data Preprocessing

#### Encode Gender Values

Categorical gender values are converted into numerical format.

```python
customer_df["Gender"] = customer_df["Gender"].replace('Female', 1)
customer_df["Gender"] = customer_df["Gender"].replace('Male', 0)
```

#### Remove Unnecessary Columns

```python
customer_df = customer_df.drop('CustomerID', axis=1)
```

---

### 4. Feature Selection and Scaling

Selected features:

- Gender
- Age
- Annual Income
- Spending Score

The features are normalized using `StandardScaler`.

```python
from sklearn.preprocessing import StandardScaler

feature_df = customer_df[['Gender', 'Age',
                          'Annual Income (k$)',
                          'Spending Score (1-100)']]

X = np.asarray(feature_df)

Clus_dataSet = StandardScaler().fit_transform(X)
```

---

### 5. Apply K-Means Clustering

The K-Means algorithm is trained using two clusters.

```python
clusterNum = 2

k_means = KMeans(
    init="k-means++",
    n_clusters=clusterNum,
    n_init=12
)

k_means.fit(Clus_dataSet)
labels = k_means.labels_
```

Cluster labels are added to the dataset:

```python
customer_df["Clus_km"] = labels
```

---

## Data Visualization

### 2D Scatter Plot

A scatter plot is used to visualize customer groups based on:

- Age
- Spending Score

```python
plt.scatter(X[:, 1], X[:, 3], c=labels.astype(float))
```

---

### 3D Visualization

A 3D plot is generated to visualize customer clusters across multiple dimensions.

```python
from mpl_toolkits.mplot3d import Axes3D
```

The visualization helps identify customer behavior patterns and cluster separation.

---

## Features Used

| Feature | Description |
|---|---|
| Gender | Customer gender |
| Age | Customer age |
| Annual Income (k$) | Annual income in thousands |
| Spending Score (1-100) | Customer spending behavior |

---

## Machine Learning Algorithm

### K-Means Clustering

K-Means is an unsupervised machine learning algorithm used to divide data into clusters based on feature similarity.

This project uses:

- `k-means++` initialization
- 2 clusters
- Multiple initialization runs (`n_init=12`)

---

## How to Run

### 1. Install Dependencies

```bash
pip install pandas numpy matplotlib scikit-learn
```

### 2. Open the Notebook

```bash
jupyter notebook source.ipynb
```

### 3. Run All Cells

Execute all notebook cells in order.

---

## Project Goal

The purpose of this project is to analyze customer behavior and identify meaningful customer groups that can help businesses improve marketing strategies and customer targeting.

