import logging
import yaml 
import config 
import shap 
import mlflow 
import mlflow.sklearn 
import joblib 
import pandas as pd 
import matplotlib.pyplot as plt 

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder ,LabelEncoder
from sklearn.compose import ColumnTransformer 
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from xgboost import XGBClassifier 
from sklearn.metrics import  (
    accuracy_score,
    precision_score,
    recall_score,
    classification_report,
    roc_auc_score,
    f1_score,
    confusion_matrix
)



# =============== LOGGING ================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("training.log"),
        logging.StreamHandler()
    ]
)


# ======== LOAD CONFIG ==============

def load_config(config_path):

    with open(config_path) as file:
        config = yaml.safe_load(file)
    return config 



# ============== LOAD DATASET ================

def load_data(file_path):

    df = pd.read_csv(file_path)
    logging.info(f"Data shape: {df.shape}")

    df['deposit'] = df['deposit'].replace({'yes':1, 'no':0})

    missing = df.isnull().sum()
    logging.info(f"Missing values: {missing[missing > 0]}")

    logging.info(f"Duplicated rows: {df.duplicated().sum()}")

    return df 


# ============== BUILD PIPELINE ===============

def build_pipeline(X):

    categorical_cols = X.select_dtypes(include=['object']).columns.tolist()
    numerical_cols = X.select_dtypes(exclude=['object']).columns.tolist()

    categorical_transformer = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='constant', fill_value='missing')),
        ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
    ])

    numerical_transformer = Pipeline(steps=[
        ('impute', SimpleImputer(strategy='median')),
        ('scale', StandardScaler())
    ])

    preprocessor = ColumnTransformer(transformers=[
        ('cat', categorical_transformer, categorical_cols),
        ('num', numerical_transformer, numerical_cols)
    ])

    return preprocessor 


# ============= MAIN FUNCTION ============

def main():

    config = load_config(config_path='/home/munyanza/Documents/_MODELS_/Bank/config.yaml')

    df = load_data(file_path=config['file_path'])

    X = df.drop(columns=config['target'])
    y = df[config['target']]
    logging.info(f"Features shape: {X.shape}")
    logging.info(f"Target distribution: {y.value_counts(normalize=True)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config['test_size'],
        random_state=config['random_state'],
        stratify=y
    )
    
    preprocessor = build_pipeline(X)

    model_pipeline  = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('classifier', XGBClassifier(
            n_estimators=config['n_estimators'],
            random_state=config['random_state']
        ))
    ])

    logging.info(f"Starting MLflow")

    with mlflow.start_run():

        model_pipeline.fit(X_train, y_train)

        prediction = model_pipeline.predict(X_test)
        pred_proba = model_pipeline.predict_proba(X_test)[:,1]

        acc = accuracy_score(y_test, prediction)
        pre = precision_score(y_test, prediction)
        recall = recall_score(y_test, prediction)
        f1 = f1_score(y_test, prediction)
        roc = roc_auc_score(y_test, pred_proba)
        cr = classification_report(y_test, prediction)
        cm = confusion_matrix(y_test, prediction)

        logging.info(f"Accuracy: {acc:.4f}")
        logging.info(f"Precision: {pre:.4f}")
        logging.info(f"Recall: {recall:.4f}")
        logging.info(f"F1: {f1:.4f}")
        logging.info(f"ROC-AUC: {roc:.4f}")
        logging.info(f"Classification Report: \n{cr}")
        logging.info(f"Confusion Matrix:\n{cm}")

        mlflow.log_param("n_estimators", config['n_estimators'])
        mlflow.log_param("Random state", config['random_state'])
        mlflow.log_metric("Accuracy", acc)
        mlflow.log_metric("Precision", pre)
        mlflow.log_metric("Recall", recall)
        mlflow.log_metric("F1", f1)
        mlflow.log_metric("ROC-AUC", roc)
        mlflow.sklearn.log_model(model_pipeline, "Xgboost_classifier")

        joblib.dump(model_pipeline, config['model_save_path'])
        logging.info(f"Model saved to {config['model_save_path']}")

        X_test_transformed = preprocessor.transform(X_test)
        xg_model = model_pipeline.named_steps['classifier']

        explainer = shap.TreeExplainer(xg_model)
        shap_values = explainer.shap_values(X_test_transformed)
        shap.summary_plot(shap_values, X_test_transformed, show=False)
        plt.savefig("shap_summary_plot.png", bbox_inches='tight')
        logging.info("Summary shap plot saved as shap_summary_plot")

if __name__ == "__main__":
    main()