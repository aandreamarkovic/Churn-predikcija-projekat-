# Churn Predikcija — Ko će nas napustiti?

## Opis projekta
Web aplikacija za predviđanje korisnika telekom kompanije koji su u riziku od odlaska (churn). Sistem koristi mašinsko učenje da pomogne marketing timu da pravovremeno reaguje i zadrži rizične korisnike.

## Tehnologije
- Python 3.14
- XGBoost — model za predikciju churn-a
- SHAP — objašnjenje predikcija
- Lifelines — Survival Analysis (Kaplan-Meier)
- Streamlit — web aplikacija
- Pandas, NumPy, Scikit-learn

## Dataset
Telco Customer Churn Dataset — 7043 korisnika, 21 karakteristika

## Funkcionalnosti
- Rangirana lista rizičnih korisnika sa prioritizacijom po očekivanom gubitku
- Pretraga korisnika po ID-u
- SHAP waterfall grafik — objašnjenje zašto je korisnik rizičan
- Progress bar rizika za svakog korisnika
- Personalizovana preporuka za svakog korisnika
- Survival Analysis — Kaplan-Meier grafik kada korisnici odlaze
- ROI kalkulacija retention kampanje
- Interaktivni filteri po riziku i tipu ugovora
- Prikaz broja korisnika po kategoriji rizika (visok/srednji/nizak)
- Tab navigacija za preglednost

## Rezultati modela
- Baseline accuracy: 73.5%
- XGBoost accuracy: 81.0%
- ROC-AUC Score: 0.86
- Poboljšanje vs baseline: +7.4%

## Pokretanje aplikacije

### Instalacija biblioteka
pip install -r requirements.txt

### Treniranje modela
python model.py

### Pokretanje aplikacije
streamlit run app.py

## Struktura projekta
- model.py — treniranje ML modela
- app.py — Streamlit web aplikacija
- requirements.txt — lista biblioteka
- WA_Fn-UseC_-Telco-Customer-Churn.csv — dataset