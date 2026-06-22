import pandas as pd 
import joblib 
import logging 


# ========== LOGGING ==============

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("testing.log"),
        logging.StreamHandler()
    ]
)


# ================ PREDICT ================

def predict():

    model = joblib.load("model.joblib")

    new_data = pd.DataFrame([{
        'age': 59,
        'job': 'admin.',
        'marital': 'married',
        'education': 'secondary',
        'default': 'no',
        'balance': 2343,
        'housing': 'yes',
        'loan': 'no',
        'contact': 'unknown',
        'day': 5,
        'month': 'may',
        'duration': 1042,
        'campaign': 1,
        'pdays': -1,
        'previous': 0,
        'poutcome': 'unknown',
    }])

    
    prediction = model.predict(new_data)[0]

    probabilities = model.predict_proba(new_data)[0]
    pred_yes = probabilities[1] * 100
    pred_no = probabilities[0] * 100

    results = "Yes" if prediction == 1 else "No"

    logging.info("=========== RESULTS ============")
    logging.info(f"Prediction: {results}")
    logging.info(f"Confidence (Yes): {pred_yes:.1f}")
    logging.info(f"Confidence (No): {pred_no:.1f}")

if __name__ == "__main__":
    predict()