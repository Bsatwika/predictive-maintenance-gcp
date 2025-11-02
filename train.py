import os, glob
import numpy as np, pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor
import joblib, matplotlib.pyplot as plt

def load_data(data_dir):
    csvs = glob.glob(os.path.join(data_dir, '*.csv'))
    if csvs:
        df = pd.read_csv(csvs[0])
        if 'RUL' in df.columns: return df
    # synthetic fallback
    n=5000; rng=np.random.RandomState(42)
    df = pd.DataFrame({
        'temp': rng.normal(60,10,n),
        'vibration': rng.normal(0.4,0.1,n),
        'pressure': rng.normal(30,5,n),
        'speed': rng.normal(1500,200,n),
    })
    df['RUL'] = np.maximum(5, 200 - (0.5*df['temp'] + 300*df['vibration'] + 0.3*df['speed']/10 + rng.normal(0,10,n)))
    return df

def main(data_dir='./data'):
    os.makedirs('models', exist_ok=True); os.makedirs('reports', exist_ok=True)
    df = load_data(data_dir)
    X = df.drop(columns=['RUL']); y = df['RUL']
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42)
    pipe = Pipeline([('scaler', StandardScaler()), ('xgb', XGBRegressor(n_estimators=250, max_depth=4, learning_rate=0.06, subsample=0.8, colsample_bytree=0.8))])
    pipe.fit(Xtr, ytr); pred = pipe.predict(Xte)
    mae = mean_absolute_error(yte, pred); print(f"MAE: {mae:.2f}")
    joblib.dump(pipe, 'models/rul_model.joblib')
    plt.figure(); plt.scatter(yte, pred, s=8); plt.xlabel('True RUL'); plt.ylabel('Predicted RUL'); plt.title('RUL Prediction'); plt.savefig('reports/rul_scatter.png', dpi=160)
    print("Saved models/rul_model.joblib and reports/rul_scatter.png")

if __name__ == '__main__':
    main()
