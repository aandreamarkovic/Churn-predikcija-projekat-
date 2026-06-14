import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.dummy import DummyClassifier
import xgboost as xgb
from lifelines import KaplanMeierFitter
import pickle


tabela = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')


tabela['TotalCharges'] = pd.to_numeric(tabela['TotalCharges'], errors='coerce')
tabela['TotalCharges'] = tabela['TotalCharges'].fillna(tabela['TotalCharges'].median())
tabela = tabela.drop('customerID', axis=1)


enkoder = LabelEncoder()
for kolona in tabela.select_dtypes(include=['object']).columns:
    tabela[kolona] = enkoder.fit_transform(tabela[kolona])


ulazni_podaci = tabela.drop('Churn', axis=1)
cilj = tabela['Churn']


trening_ulaz, test_ulaz, trening_cilj, test_cilj = train_test_split(
    ulazni_podaci, cilj, test_size=0.2, random_state=42
)


baseline_model = DummyClassifier(strategy='most_frequent')
baseline_model.fit(trening_ulaz, trening_cilj)
print(f"Baseline tacnost: {baseline_model.score(test_ulaz, test_cilj):.4f}")


model = xgb.XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1, random_state=42)
model.fit(trening_ulaz, trening_cilj)
print(f"XGBoost tacnost: {model.score(test_ulaz, test_cilj):.4f}")
print(f"ROC-AUC: {roc_auc_score(test_cilj, model.predict_proba(test_ulaz)[:,1]):.4f}")


survival_model = KaplanMeierFitter()
survival_model.fit(durations=tabela['tenure'], event_observed=tabela['Churn'])
print("Survival analysis gotova!")


pickle.dump(model, open('model.pkl', 'wb'))
pickle.dump(ulazni_podaci.columns.tolist(), open('kolone.pkl', 'wb'))
pickle.dump(survival_model, open('survival.pkl', 'wb'))
print("Sve sacuvano!")