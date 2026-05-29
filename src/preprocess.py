import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

def get_preprocessor(numerical_cols, categorical_cols):
    """
    Creates a scikit-learn ColumnTransformer for preprocessing.
    - Numerical columns: Imputed with median.
    - Categorical columns: Imputed with most frequent, encoded with OneHotEncoder.
    """
    # Preprocessing for numerical data: median imputation
    numerical_transformer = SimpleImputer(strategy='median')
    
    # Preprocessing for categorical data: most frequent imputation, then OneHotEncoder
    categorical_transformer = Pipeline(steps=[
        ('imputer', SimpleImputer(strategy='most_frequent')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])
    
    # Bundle preprocessing for numerical and categorical data
    preprocessor = ColumnTransformer(
        transformers=[
            ('num', numerical_transformer, numerical_cols),
            ('cat', categorical_transformer, categorical_cols)
        ]
    )
    
    return preprocessor
