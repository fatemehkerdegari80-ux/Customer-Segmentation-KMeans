# Customer Segmentation using K-Means Clustering

A Data Science project that groups customers into different segments based on their demographics and spending habits using Unsupervised Learning.

# 🚀 How it Works & Setup
### 1. PROJECT GOAL:
 - Analyze customer data (Age, Gender, Income, Spending Score).
 - Group similar customers together to help in targeted marketing.

### 2. MACHINE LEARNING WORKFLOW:
 - Pre-processing: Label Encoding for Gender and dropping unnecessary IDs.
 - Scaling: Using StandardScaler to normalize data for better clustering.
 - Algorithm: K-Means Clustering (k=2).
 - Visualization: 2D and 3D scatter plots to show customer segments.

### 3. REQUIREMENTS:
```bash
pip install pandas numpy matplotlib scikit-learn
```
### 4. QUICK START:
 - Place 'Customer.csv' in the project folder.
 - Ensure the code reads: pd.read_csv("Customer.csv")
 - Run the script to generate 2D and 3D cluster visualizations.

### 5. KEY FINDINGS:
 - Customers are automatically labeled and grouped into 'Clus_km' categories.
