# Import necessary libraries
from typing import Dict, Any
import re
import logging
from datetime import datetime

import pandas as pd
import numpy as np
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split

class DataPrep:
    """
    A class used to clean and preprocess data(In this case Customer Churn).

    Attributes:
    -----------
    config (Dict[str, Any]): Configuration dictionary containing parameters for data cleaning and preprocessing.
    preprocessor (ColumnTransformer): A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
    """

    def __init__(self, config: Dict[str, Any]):
        """
        Initialize DataPrep class with config.

        Args:
        -----
        config (Dict[str, Any]): Configuration dictionary containing parameters for data cleaning and preprocessing.
        """
        self.config = config
        self.preprocessor = self._create_preprocessor()

    def clean_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Cleans the input DataFrame by performing several preprocessing steps.
        
        Args:
        -----
        df (pd.DataFrame): The input raw data.
            
        Returns:
        --------
        pd.DataFrame: Cleaned DataFrame.
        """
        # Function body
        logging.info("Starting data cleaning.")
        # Drop index feature Unnamed: 0 if exists
        if 'Unnamed: 0' in df.columns:
            df = df.drop(columns=['Unnamed: 0'])
        # Drop missing and duplicate values
        df = self._drop_values(df)
        # Convert features to numerical representation
        df = self._convert_features(df)
        # Drop impossible values (e.g negative values or extreme ages like 342 years)
        df = self._clean_bad_data(df)
        # Create new features
        df = self._create_new_features(df)
        # Drop columns from config
        df = df.drop(columns=self.config["columns_to_drop"])
        logging.info("Data cleaning completed.")
        return df

    def _create_preprocessor(self) -> ColumnTransformer:
            """
            Creates preprocessor pipeline to transform numerical, nominal, and ordinal features.

            Returns:
            --------
            ColumnTransformer: A preprocessor pipeline.
            """
            # None of the features require transformation for tree-based models
            preprocessor = ColumnTransformer(
                transformers=[
                    ('num', 'passthrough', self.config['numerical_features']),
                    ('nom', 'passthrough', self.config['nominal_features']),
                    ('ord', 'passthrough', self.config['ordinal_features'])
                ],
                remainder='passthrough',
                n_jobs=-1
            )
            
            return preprocessor

    @staticmethod
    def _drop_values(df: pd.DataFrame) -> pd.DataFrame:
        """
        Drops missing rows and duplicates in dataset
        
        Args:
            df (pd.DataFrame): DataFrame
        
        Returns:
            pd.DataFrame: Cleaned DataFrame
        """
        # Drop missing values
        df = df.dropna(subset=['Customer_ID', 'Average_Order_Value', 
                       'Last_Login_Days_Ago', 'Orders_Last_Quarter', 
                       'Complaints_Last_Year', 'Average_Delivery_Time', 
                       'Loyalty_Program_Member'])
        # Drop duplicates
        df = df.drop_duplicates()
        df = df.sort_values('Customer_ID').drop_duplicates('Customer_ID', keep='first')

        return df

    @staticmethod
    def _convert_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Standardize categories in features and convert to numerical representation

        Args:
        -----
        df(pd.DataFrame): Dataframe

        Returns:
        --------
        pd.DataFrame: DataFrame with cleaned features.
        """
        # Convert Churn_Next_Quarter
        df['Churn_Next_Quarter'] = df['Churn_Next_Quarter'].replace({'Yes': 1, 'No': 0})
        # Convert Gender
        df['Gender'] = df['Gender'].replace({'Male': 1, 'Female': 0, 'Other': 2})
        # Convert Loyalty_Program_Member
        df['Loyalty_Program_Member'] = df['Loyalty_Program_Member'].replace({'Yes': 1, 'No': 0})

        return df
    
    @staticmethod
    def _clean_bad_data(df: pd.DataFrame) -> pd.DataFrame:
        """
        Removes rows with impossible values or extreme outliers.
        Logs all removals for audit trail.
        
        Args:
            df (pd.DataFrame): Raw input data
            
        Returns:
            pd.DataFrame: Cleaned data with invalid rows removed
        """
        df = df.copy()
        initial_count = len(df)
        
        print(f"Starting data cleaning — initial rows: {initial_count}")
        
        # Define lower bounds (impossible/negative values)
        lower_bounds = {
            'Age': 16,
            'Tenure': 0,
            'Average_Order_Value': 0.01,
            'Last_Login_Days_Ago': 0,
            'Orders_Last_Quarter': 0,
            'Complaints_Last_Year': 0,
            'Average_Delivery_Time': 0.1
        }
        
        lower_mask = pd.Series([False] * len(df), index=df.index)
        print("\nChecking lower bounds...")
        for col, min_val in lower_bounds.items():
            if col in df.columns:
                bad = df[col] < min_val
                count = bad.sum()
                if count > 0:
                    print(f"  {col:25} < {min_val:6} → {count:4} rows")
                    lower_mask |= bad
        
        # Define upper bounds (extreme outliers — your rules)
        print("\nChecking upper bound outliers...")
        upper_mask = pd.Series([False] * len(df), index=df.index)
        
        upper_rules = [
            ('Age', 90, df['Age'] > 90),
            ('Tenure', 120, df['Tenure'] > 120),
            ('Average_Delivery_Time', 24, df['Average_Delivery_Time'] > 24),
            ('Average_Order_Value', 500, df['Average_Order_Value'] > 500),
            ('Orders_Last_Quarter', 90, df['Orders_Last_Quarter'] > 90),
            ('Complaints_Last_Year', 20, df['Complaints_Last_Year'] > 20),
            ('Last_Login_Days_Ago', 365, df['Last_Login_Days_Ago'] > 365),
        ]
        
        for col, limit, condition in upper_rules:
            if col in df.columns:
                count = condition.sum()
                if count > 0:
                    print(f"  {col:25} > {limit:6} → {count:4} rows")
                    upper_mask |= condition
        
        # Combine masks and drop
        final_bad_mask = lower_mask | upper_mask
        total_removed = final_bad_mask.sum()
        
        df = df[~final_bad_mask].reset_index(drop=True)
        
        print(f"\nData cleaning complete:")
        print(f"   • Removed {total_removed} invalid/outlier rows")
        print(f"   • Final dataset: {len(df):,} rows ({initial_count - len(df)} removed)")
        if total_removed == 0:
            print("   No invalid values found — data is clean!")
        
        return df
    
    @staticmethod
    def _create_new_features(df: pd.DataFrame) -> pd.DataFrame:
        """
        Creates engineered features based on EDA insights:
        - Complaints_Binned - binned complaints into None/Low/High
        - Login_Binned - binned Last_Login_Days_Ago into Recent/Moderate/Inactive
        - Recency_x_Delivery - recent + slow = lethal combination
        - Freq_x_Delivery - slow delivery hurts frequent buyers more
        - Loyalty_x_Freq - loyal high-frequency = golden customers
        - Tenure_x_Freq - long-tenure + high frequency = super sticky
        - Complaints_x_Recency - recent disengagement + complaints = immediate churn risk

        Args:
            df (pd.DataFrame): Input DataFrame with raw/cleaned features

        Returns:
            pd.DataFrame: DataFrame with new predictive features added
        """    
        df = df.copy()
        logging.info("Creating engineered features from EDA insights...")

        # Binned Complaints_Last_Year to None/Low/High
        df['Complaints_Binned'] = pd.cut(
                                        df['Complaints_Last_Year'],
                                        bins=[-1, 0, 3, float('inf')],           # -1 → 0 | 0–3 → 1-3 | 3+ → 4+
                                        labels=['0', '1', '2'],
                                        include_lowest=True
                                    ).astype('category')

        # Binned Last_Login_Days_Ago to Recent/Moderate/Inactive
        df['Login_Binned'] = pd.cut(
                                    df['Last_Login_Days_Ago'],
                                    bins=[-float('inf'), 3, 9, float('inf')],   #  0–3 | 3–9 | 9+ 
                                    labels=['0', '1', '2'],                    # 0 = 0–3 days | 1 = 3–9 days | 2 = 9+ days
                                    include_lowest=True
                                ).astype('category')

        # 1. Recency × Delivery Time (recent + slow = lethal combination)
        df['Recency_x_Delivery'] = df['Last_Login_Days_Ago'] * df['Average_Delivery_Time']

        # 2. Frequency × Delivery Time (slow delivery hurts frequent buyers more)
        df['Freq_x_Delivery'] = df['Orders_Last_Quarter'] * df['Average_Delivery_Time']

        # 3. Loyalty × Frequency (loyal high-frequency = golden customers)
        df['Loyalty_x_Freq'] = df['Loyalty_Program_Member'].astype(int) * df['Orders_Last_Quarter']

        # 4. Tenure × Frequency (long-tenure + high frequency = super sticky)
        df['Tenure_x_Freq'] = df['Tenure'] * df['Orders_Last_Quarter']

        # 5. Bonus: Complaints × Recency (recent disengagement + complaints = immediate churn risk)
        df['Complaints_x_Recency'] = df['Complaints_Binned'].cat.codes * df['Last_Login_Days_Ago']

        logging.info("Engineered features created successfully:")
        new_features = [
            'Complaints_Binned',
            'Login_Binned',
            'Recency_x_Delivery',
            'Freq_x_Delivery',
            'Loyalty_x_Freq',
            'Tenure_x_Freq',
            'Complaints_x_Recency'
        ]
        logging.info(f"   → Added {len(new_features)} new features: {new_features}")

        return df