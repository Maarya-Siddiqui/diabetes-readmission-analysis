''' 
Maarya Siddiqui
CPS803 W2026
December 4, 2026

Exploring the UCI "Diabetes 130 US Hospitals For Years 1999-2008 via clustering" 

Looks into 130 US hospitals. Each instance is diabetic patient record, who underwent labs
was prescribed meds, and stayed for up to 2 weeks. 

Goal is to determine the early readmission of patients with 30 day discharge.

Instances: 101766
Total Columns: 50
Features: 47
ID Columns: 2
Classes: 1

'''

from ucimlrepo import fetch_ucirepo
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import VarianceThreshold
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from scipy.stats import chi2_contingency


# Import dataset from UCI repo
dataset = fetch_ucirepo(id=296)
print("\nIMPORTED DATASET")

# ====================================================================
# ORGANIZING DATA
# ====================================================================

# data (as pandas dataframes) 
X = dataset.data.features       # does not contain any ID columns
y = dataset.data.targets        # readmitted class column with values {'NO', '>30', '<30'}

print("\nORIGINAL SHAPE")
print(X.shape)

# Target class = ['readmitted'] with values {'NO', '>30', '<30'}
# print(y['readmitted'].unique())

# ====================================================================
# PREPROCESSING
# ====================================================================

print("\nBEGIN PREPROCESSING ==========")

# 1. Drop columns containing many null entries
# Count missing values in each column
missing = X.isnull().sum()
# print(missing[missing > 0].sort_values(ascending=False))

X = X.drop(columns=['weight', 'medical_specialty', 'payer_code'])

print("\nSHAPE AFTER PRUNING NULL ATTRIBUTES")
print(X.shape)

# 2. Drop columns that have the same value 99.99% of the time
static_cols = [c for c in X.columns
                if X[c].value_counts(normalize=True).max() >= 0.9999] 

# Visualize what columns are part of static_cols
# Most are medications, all diabetic patients are either taking/not taking these meds so no useful info here
# for c in static_cols:
#    print(X[c].value_counts())

X = X.drop(columns=static_cols)
print("\nSHAPE AFTER PRUNING CONSTANT ATTRIBUTES")
print(X.shape)

# 3. Fill missing values that are still relevant
X = X.fillna({
    'max_glu_serum': 'Not Measured',
    'A1Cresult': 'Not Measured',
    'race': 'Unknown',
    'diag_1': 'Unknown',
    'diag_2': 'Unknown',
    'diag_3': 'Unknown'})

# 4. Convert feature ID columns from int to str, so they aren't used as magnitudes
# They are numerical representations of categories
id_cols = ['admission_type_id', 'discharge_disposition_id', 'admission_source_id']
X[id_cols] = X[id_cols].astype(str)  

print("\nDROPPED & FILLED IN COLUMNS...")
print(X.shape)

# 5. one-hot encoding --> convert categorical variables into multiple binary columns
# Necessary because KMeans Clustering performs euclidean distance calculations
c_cols = X.select_dtypes(exclude='number').columns
X_clean = pd.get_dummies(X, columns=c_cols, dtype=float)

# 6. standardize numerical columns, so each numerical column has equal predictive power
n_cols = X.select_dtypes(include='number').columns
X_clean[n_cols] = StandardScaler().fit_transform(X_clean[n_cols])

print("\nPERFORMED ONE-HOT ENCODING & STANDARDIZATION...")
print(X_clean.shape)

# 7. Remove one-hot columns that are almost always constant
# Calculate variance of each column and drop it if below 0.01
vt = VarianceThreshold(threshold=0.01)
X_clean = pd.DataFrame(vt.fit_transform(X_clean),
                        columns=X_clean.columns[vt.get_support()],
                        index=X_clean.index)
         
print("\nAPPLIED VARIANCE THRESHOLD...")
print(X_clean.shape)

# 8. Remove highly correlated columns by building a correlation matrix, only look at upper part of matrix (symmetric)
correlated = X_clean.corr().abs()
upper = correlated.where(np.triu(np.ones(correlated.shape), k=1).astype(bool))
related_cols = [c for c in upper.columns if (upper[c] > 0.9).any()]
X_clean = X_clean.drop(columns=related_cols)

print("\nDROPPED HIGHLY CORRELATED COLUMNS...")
print(X_clean.shape)

print("\nEND OF PREPROCESSING ==========")

# ====================================================================
# MINI-BATCH K-MEANS CLUSTERING
# ====================================================================

print("\nMINI-BATCH K-MEANS CLUSTERING ==========")

# Initialize the clustering algorithm
km = MiniBatchKMeans(
    n_clusters=3,       # number of clusters to identify
    batch_size=1024,    # number of data points processed per mini-batch
    max_iter=100,       # max number of iterations
    random_state=42,    # ensures reproducable results
    n_init=10           # number of initializations to try
)

# Train model
clusters = km.fit_predict(X_clean)

# Store clusters formed through model
X_clean['Cluster'] = clusters

print("\nCLUSTER DISTRIBUTION")
print(X_clean['Cluster'].value_counts())

print("\nCLUSTERING COMPLETE ==========")

# ====================================================================
# CLUSTER EVALUATION
# ====================================================================

print("\nEVALUATING CLUSTERS AGAINST TRUE READMISSION LABELS ==========")

results = pd.DataFrame({'Cluster':clusters, 'Readmission':y['readmitted']})

print("\nCLUSTER VS READMISSION")
# show % of patients in each readmission category within each cluster
print(pd.crosstab(results['Cluster'], results['Readmission'], normalize='index').round(3))

# ====================================================================
# FEATURE ANALYSIS BY CLUSTER
# ====================================================================
# Add cluster assignments back to original dataset
clustered_data = X.copy()
clustered_data['Cluster'] = clusters

# Compare age, race, medication distributions per cluster
# ensure output is not truncated
pd.set_option('display.max_columns', None) 
pd.set_option('display.width', None)

cols = [
    'age',          # patients age
    'race',         # patients race
    'insulin',      # patients insulin treatment status
    'metformin',    # patients metformin treatment status
    'change'        # whether diabetes medication was changed during hospitalization
]

for c in cols:
    print("\nDISTRIBUTION OF " + c.upper())
    print(pd.crosstab(
        clustered_data['Cluster'],
        clustered_data[c],
        normalize='index'
    ).round(3))


# ====================================================================
# STATISTICAL SIGNIFICANCE, CLUSTER SEPARATION MEASURES
# ====================================================================
# calculating silhouette score based on 5000 instances
sil_score = silhouette_score(
    X_clean.drop(columns=['Cluster'],errors='ignore'),
    clusters,
    sample_size=5000,
    random_state=42
)

print("\nSilhouette Score: ", sil_score)

# performing chi-square test
c = pd.crosstab(
    results['Cluster'],
    results['Readmission']
)

# chi-value, p-value, degrees of freedom, expected value
chi2, p, dof, expected = chi2_contingency(c)

print("Chi-Square: ", chi2)
print("Degrees of Freedom: ", dof)
print("p-value: ", p)









