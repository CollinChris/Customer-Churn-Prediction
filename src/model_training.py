# Standard library imports
import logging
from typing import Any, Dict, Tuple

# Related third-party imports
import pandas as pd
import numpy as np
import importlib
import lightgbm
from tabulate import tabulate
from sklearn.compose import ColumnTransformer
from sklearn.svm import LinearSVC
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline

class ModelTraining:
    """
    A class to train and evaluate ML models on Customer Churn dataset.

    Attributes:
    ------------
    config: (Dict[str, Any])
        Configuration dictionary containing parameters for model training & evauluation.
    preprocessor: sklearn.compose.ColumnTransformer
        A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
    """

    def __init__(self, config: Dict[str, Any], preprocessor: ColumnTransformer):
        """
        Initialize model_training class with config & preprocessor.

        Args:
        ------
            config(Dict[str, Any]): Configuration dictionary containing parameters for model training & evaluation.
            preprocessor(sklearn.compose.ColumnTransformer): A preprocessor pipeline for transforming numerical, nominal, and ordinal features.
        """
        self.config = config
        self.preprocessor = preprocessor

    def split_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.Series]:
        """
        Splits data into training, validation, and test sets.

        Args:
        -----
        df(pd.DataFrame): The input DataFrame containing the cleaned data.

        Returns:
        --------
        Tuple[pd.DataFrame..., pd.Series...]: A tuple containing the training, validation, and test features(pd.DataFrame, X) and target variables(Series, y).
        """
        logging.info("Starting data splitting.")
        # Separate data into features and target variable
        X = df.drop(columns= self.config["target_column"])
        y = df[self.config["target_column"]]
        # Split the data into training (80%) and test-validation (20%) sets
        X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size= self.config["val_test_size"], random_state=42, stratify=y)
        # Split the test-validation set (20%) into validation (10%) and test (10%) sets
        X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size= self.config["val_size"], random_state=42, stratify=y_temp)
        logging.info("Data splitting completed.")
        return X_train, X_val, X_test, y_train, y_val, y_test

    def train_and_evaluate_baseline_models(
        self, 
        X_train: pd.DataFrame, 
        y_train: pd.Series, 
        X_val: pd.DataFrame, 
        y_val: pd.Series
    ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        logging.info("Starting baseline model training & evaluation.")
        pipelines = {}
        metrics = {}

        # Fit preprocessor once → feature names are locked
        X_train_prep = self.preprocessor.fit_transform(X_train)
        X_val_prep = self.preprocessor.transform(X_val)
        feature_names = self.preprocessor.get_feature_names_out()

        for model_name, cfg in self.config["models"].items():
            module_name, class_name = cfg["model"].rsplit(".", 1)
            model_class = getattr(importlib.import_module(module_name), class_name)

            if "estimator" in cfg:
                est_cfg = cfg["estimator"]
                est_module, est_class = est_cfg["class"].rsplit(".", 1)
                est_class_obj = getattr(importlib.import_module(est_module), est_class)
                estimator = est_class_obj(**est_cfg["params"])
                model = model_class(estimator=estimator, **cfg.get("params", {}))
            else:
                model = model_class(**cfg.get("params", {}))

            logging.info(f"Training baseline {model_name}...")

            if model_name == "CatBoost":
                cat_indices = [i for i, name in enumerate(feature_names)
                              if any(x in name for x in ['Complaints_Binned', 'Login_Binned', 'Loyalty_Program_Member'])]
                model.fit(
                    X_train_prep, y_train,
                    cat_features=cat_indices,
                    eval_set=(X_val_prep, y_val),
                    verbose=False,
                    use_best_model=True
                )

            elif model_name == "XGBoost":
                model.fit(
                    X_train_prep, y_train,
                    eval_set=[(X_val_prep, y_val)],
                    verbose=False
                )

            elif model_name == "LightGBM":
                model.fit(
                    X_train_prep, y_train,
                    eval_set=[(X_val_prep, y_val)],
                    callbacks=[
                        lightgbm.early_stopping(50, verbose=False),
                        lightgbm.log_evaluation(0)
                    ]
                )

            # Rebuild pipeline with the trained model
            pipeline = Pipeline([
                ("preprocessor", self.preprocessor),
                ("model", model)
            ])
            pipelines[model_name] = pipeline

            metrics[model_name] = self._evaluate_model(pipeline, X_val, y_val, model_name)
            logging.info(f"{model_name} baseline trained & evaluated.")

        return pipelines, metrics
            
    def train_and_evaluate_tuned_models(
        self, X_train: pd.DataFrame, y_train: pd.Series,
        X_val: pd.DataFrame, y_val: pd.Series
    ) -> Tuple[Dict[str, Pipeline], Dict[str, Dict[str, float]]]:
        """
        Perform hyperparameter tuning for classification models and evaluate them.
        """
        logging.info("Starting hyperparameter tuning and evaluation.")
        tuned_models = {}
        tuned_metrics = {}
        cv = self.config["cv"]
        scoring = self.config["scoring"]

        # Pre-fit preprocessor once — critical for correct categorical indices
        X_train_prep = self.preprocessor.fit_transform(X_train)
        X_val_prep = self.preprocessor.transform(X_val)
        feature_names_out = self.preprocessor.get_feature_names_out()

        for model_name, model_config in self.config["models"].items():
            # NEW: Look inside tuning block
            tuning_config = model_config.get("tuning", {})
            if not tuning_config.get("enabled", False):
                logging.info(f"Skipping {model_name} — tuning not enabled")
                continue

            if "param_grid" not in tuning_config:
                logging.info(f"Skipping {model_name} — no param_grid inside tuning block")
                continue

            logging.info(f"Starting hyperparameter tuning for {model_name}...")

            module_name, class_name = model_config["model"].rsplit(".", 1)
            model_class = getattr(importlib.import_module(module_name), class_name)
            model = model_class(**model_config["params"])

            pipeline = Pipeline([
                ("preprocessor", self.preprocessor),
                ("model", model)
            ])

            # Use the param_grid that already has model__ prefix (as in your config)
            param_grid = tuning_config["param_grid"]

            # FIT PARAMS — early stopping
            fit_params = {}
            if model_name == "XGBoost":
                fit_params = {
                    "model__eval_set": [(X_val_prep, y_val)],
                    "model__verbose": False
                }
            elif model_name == "LightGBM":
                fit_params = {
                    "model__eval_set": [(X_val_prep, y_val)],
                    "model__callbacks": [
                        lightgbm.early_stopping(100, verbose=False),
                        lightgbm.log_evaluation(0)
                    ]
                }
            elif model_name == "CatBoost":
                cat_indices = [
                    i for i, name in enumerate(feature_names_out)
                    if any(cat in name for cat in ['Complaints_Binned', 'Login_Binned', 'Loyalty_Program_Member'])
                ]
                fit_params = {
                    "model__cat_features": cat_indices,
                    "model__eval_set": (X_val_prep, y_val),
                    "model__verbose": False,
                    "model__use_best_model": True
                }

            # GridSearchCV
            grid_search = GridSearchCV(
                estimator=pipeline,
                param_grid=param_grid,
                cv=cv,
                scoring=scoring,
                n_jobs=-1,
                refit=True
            )

            grid_search.fit(X_train, y_train, **fit_params)

            best_model = grid_search.best_estimator_
            tuned_models[model_name] = best_model

            metrics = self._evaluate_model(best_model, X_val, y_val, f"{model_name} (Tuned)")
            tuned_metrics[model_name] = metrics

            logging.info(
                f"{model_name} hyperparameter tuning completed. "
                f"Best parameters: {grid_search.best_params_}"
            )

        return tuned_models, tuned_metrics

    def evaluate_final_model(self, model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series, model_name: str) -> Dict[str, float]:
        """
        Evaluate final model on test set and log metrics.

        Args:
        -----
        model (sklearn.pipeline.Pipeline): The trained model pipeline.
        X_test (pd.DataFrame): Test features.
        y_test (pd.Series): Test target variable (price_category).
        model_name (str): Name of the model.

        Returns:
        --------
        Dict[str, float]: A dictionary containing evaluation metrics.
        """
        # Predict on test set
        y_test_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_test_pred)
        
        # Binary classification
        if len(np.unique(y_test)) == 2:
            tn, fp, fn, tp = cm.ravel()
            accuracy = accuracy_score(y_test, y_test_pred)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        else:
            # Multi-class
            accuracy = accuracy_score(y_test, y_test_pred)
            precision = precision_score(y_test, y_test_pred, average='weighted', zero_division=0)
            recall = recall_score(y_test, y_test_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_test_pred, average='weighted', zero_division=0)

        # ROC-AUC
        roc_auc = None
        try:
            if len(np.unique(y_test)) == 2:
                y_proba = model.predict_proba(X_test)[:, 1]
                roc_auc = roc_auc_score(y_test, y_proba)
            else:
                y_proba = model.predict_proba(X_test)
                roc_auc = roc_auc_score(y_test, y_proba, multi_class='ovr', average='weighted')
        except:
            pass

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'specificity': specificity
        }
        if roc_auc is not None:
            metrics['roc_auc'] = roc_auc

        # Logging
        logging.info(f"Final test metrics for {model_name}:")
        for k, v in metrics.items():
            logging.info(f"{k}: {v:.4f}")
        logging.info(f"Confusion Matrix:\n{tabulate(cm, tablefmt='grid')}")

        return metrics

    def _evaluate_model(self, model: Pipeline, X_val: pd.DataFrame, y_val: pd.Series, model_name: str) -> Dict[str, float]:
        """
        Evaluate model on validation set and return metrics.

        Args:
        -----
        model (sklearn.pipeline.Pipeline): The trained model pipeline.
        X_val (pd.DataFrame): Validation features.
        y_val (pd.Series): Validation target variable.
        model_name (str): Name of the model.

        Returns:
        --------
        Dict[str, float]: A dictionary containing evaluation metrics.
        """
        # Predict on validation set
        y_val_pred = model.predict(X_val)
        cm = confusion_matrix(y_val, y_val_pred)

        # Binary Classification
        if len(np.unique(y_val)) == 2:
            tn, fp, fn, tp = cm.ravel()
            accuracy = accuracy_score(y_val, y_val_pred)
            precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

        # Multi-class classification
        else:
            accuracy = accuracy_score(y_val, y_val_pred)
            precision = precision_score(y_val, y_val_pred, average='weighted', zero_division=0)
            recall = recall_score(y_val, y_val_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_val, y_val_pred, average='weighted', zero_division=0)

            # Weighted specificity
            specificities = []
            weights = np.bincount(y_val) / len(y_val)
            for i in range(cm.shape[0]):
                tn = cm.sum() - (cm[i, :].sum() + cm[:, i].sum() - cm[i, i])
                fp = cm[:, i].sum() - cm[i, i]
                specificity_i = tn / (tn + fp) if (tn + fp) > 0 else 0.0
                specificities.append(specificity_i)
            specificity = np.average(specificities, weights=weights) if specificities else 0.0

        # Roc-auc
        roc_auc = None
        try:
            if len(np.unique(y_val)) == 2:
                y_val_proba = model.predict_proba(X_val)[:, 1]
                roc_auc = roc_auc_score(y_val, y_val_proba)
            else:
                y_val_proba = model.predict_proba(X_val)
                roc_auc = roc_auc_score(y_val, y_val_proba, multi_class='ovr', average='weighted')
        except Exception:
            roc_auc = None

        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'specificity': specificity
        }
        if roc_auc is not None:
            metrics['roc_auc'] = roc_auc

        logging.info(f"Validation metrics for {model_name}:")
        for metric_name, metric_value in metrics.items():
            logging.info(f"{metric_name}: {metric_value:.4f}")

        logging.info(f"Confusion Matrix:\n{tabulate(cm, tablefmt='grid')}")

        return metrics
    
    def tune_and_set_threshold(
            self,
            model: Pipeline,
            X_val: pd.DataFrame,
            y_val: pd.Series,
            config: Dict[str, Any]
        ) -> float:
            """
            Tunes the classification threshold using validation set and updates config.
            Returns the best threshold.

            Args:
                model (Pipeline): Trained model with predict_proba
                X_val (pd.DataFrame): Validation features
                y_val (pd.Series): Validation labels
                config (Dict): Full config dictionary (will be updated with best_threshold)

            Returns:
                float: Optimal threshold
            """
            tuning_cfg = config.get("threshold_tuning", {})
            if not tuning_cfg.get("enabled", False):
                logging.info("Threshold tuning disabled. Using default threshold = 0.5")
                config["best_threshold"] = 0.5
                return 0.5

            min_recall = tuning_cfg["min_recall"]
            precision_weight = tuning_cfg.get("precision_weight", 1.0)
            recall_weight = tuning_cfg.get("recall_weight", 1.0)
            granularity = tuning_cfg.get("granularity", 1000)

            logging.info(f"Tuning threshold on validation set (min_recall >= {min_recall})...")

            best_threshold, thresh_metrics = self._tune_threshold(
                model=model,
                X_val=X_val,
                y_val=y_val,
                min_recall=min_recall,
                precision_weight=precision_weight,
                recall_weight=recall_weight,
                granularity=granularity
            )

            # Update config for production use
            config["best_threshold"] = float(best_threshold)
            logging.info(f"Optimal threshold = {best_threshold:.4f} → saved to config")

            return best_threshold

    def evaluate_with_threshold(
            self,
            model: Pipeline,
            X_test: pd.DataFrame,
            y_test: pd.Series,
            threshold: float,
            model_name: str = "Model"
        ) -> Dict[str, float]:
            """
            Evaluates a model on the test set using a custom probability threshold.
            Logs full metrics and returns them.

            Args:
                model (Pipeline): Trained model with predict_proba
                X_test (pd.DataFrame): Test features
                y_test (pd.Series): True labels
                threshold (float): Custom decision threshold
                model_name (str): Name for logging

            Returns:
                Dict[str, float]: Metrics at the given threshold
            """
            logging.info(f"Evaluating {model_name} on test set @ threshold = {threshold:.4f}")

            y_test_proba = model.predict_proba(X_test)[:, 1]
            y_test_pred = (y_test_proba >= threshold).astype(int)

            precision = precision_score(y_test, y_test_pred, zero_division=0)
            recall = recall_score(y_test, y_test_pred, zero_division=0)
            f1 = f1_score(y_test, y_test_pred, zero_division=0)
            accuracy = accuracy_score(y_test, y_test_pred)
            tn, fp, fn, tp = confusion_matrix(y_test, y_test_pred).ravel()
            specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

            metrics = {
                "accuracy": accuracy,
                "precision": precision,
                "recall": recall,
                "f1_score": f1,
                "specificity": specificity,
                "threshold": threshold,
                "n_predicted_no_show": int(y_test_pred.sum()),
                "n_actual_no_show": int(y_test.sum())
            }

            # Pretty logging
            logging.info(f"FINAL TEST METRICS @ threshold = {threshold:.4f}:")
            logging.info(f"   Precision     : {precision:.4f}")
            logging.info(f"   Recall       : {recall:.4f}")
            logging.info(f"   F1-score     : {f1:.4f}")
            logging.info(f"   Specificity  : {specificity:.4f}")
            logging.info(f"   Accuracy     : {accuracy:.4f}")
            logging.info(f"   Predicted    : {metrics['n_predicted_no_show']} / Actual: {metrics['n_actual_no_show']}")

            # Confusion matrix
            cm = confusion_matrix(y_test, y_test_pred)
            cm_table = tabulate(cm, tablefmt="grid", headers=["Pred: Show", "Pred: No-Show"], showindex=["True: Show", "True: No-Show"])
            logging.info(f"Confusion Matrix:\n{cm_table}")

            return metrics
    
    def _tune_threshold(
        self,
        model: Pipeline,
        X_val: pd.DataFrame,
        y_val: pd.Series,
        min_recall: float = 0.60,
        precision_weight: float = 1.0,
        recall_weight: float = 1.0,
        granularity: int = 1000
    ) -> Tuple[float, Dict[str, float]]:
        """
        Tunes the classification threshold on validation set to maximize a weighted F-score
        (precision vs recall trade-off) while ensuring recall >= min_recall.

        Args:
            model (Pipeline): Trained model with predict_proba
            X_val (pd.DataFrame): Validation features
            y_val (pd.Series): True labels
            min_recall (float): Minimum acceptable recall (e.g. 0.60 = catch at least 60% of no-shows)
            precision_weight (float): Higher = favor precision more
            recall_weight (float): Higher = favor recall more
            granularity (int): Number of thresholds to try (default 1000 = 0.001 steps)

        Returns:
            Tuple[float, Dict]: Best threshold and metrics at that threshold
        """
        logging.info(f"Tuning classification threshold (min_recall >= {min_recall})...")

        y_proba = model.predict_proba(X_val)[:, 1]
        thresholds = np.linspace(0.01, 0.99, granularity)

        best_threshold = 0.5
        best_score = -np.inf
        best_metrics = {}

        for thresh in thresholds:
            y_pred = (y_proba >= thresh).astype(int)

            precision = precision_score(y_val, y_pred, zero_division=0)
            recall = recall_score(y_val, y_pred, zero_division=0)

            if recall < min_recall:
                continue  # Skip thresholds that don't meet business requirement

            # Weighted F-score (you can adjust weights)
            score = (precision_weight * precision + recall_weight * recall) / (precision_weight + recall_weight)
            # Or use F-beta with beta = recall_weight / precision_weight

            if score > best_score:
                best_score = score
                best_threshold = thresh
                best_metrics = {
                    "threshold": thresh,
                    "precision": precision,
                    "recall": recall,
                    "f1_score": f1_score(y_val, y_pred, zero_division=0),
                    "specificity": recall_score(y_val, y_pred, pos_label=0),
                    "accuracy": accuracy_score(y_val, y_pred),
                    "n_predicted_no_show": y_pred.sum(),
                    "n_actual_no_show": y_val.sum(),
                }

        if best_metrics:
            logging.info("Threshold tuning completed!")
            logging.info(f"   Best threshold : {best_metrics['threshold']:.4f}")
            logging.info(f"   Precision      : {best_metrics['precision']:.4f}")
            logging.info(f"   Recall         : {best_metrics['recall']:.4f} (>= {min_recall})")
            logging.info(f"   F1-score       : {best_metrics['f1_score']:.4f}")
            logging.info(f"   Specificity    : {best_metrics['specificity']:.4f}")
            logging.info(f"   Predicted no-shows: {best_metrics['n_predicted_no_show']} / {best_metrics['n_actual_no_show']}")
        else:
            logging.warning(f"No threshold found meeting min_recall={min_recall}. Using default 0.5")
            best_threshold = 0.5
            y_pred = model.predict(X_val)
            best_metrics = self._evaluate_model(model, X_val, y_val, "Default Threshold")[0]

        return best_threshold, best_metrics
    
