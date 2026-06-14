import streamlit as st
import pandas as pd
import pickle
import shap
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

model = pickle.load(open('model.pkl', 'rb'))
kolone = pickle.load(open('kolone.pkl', 'rb'))
survival_model = pickle.load(open('survival.pkl', 'rb'))

tabela = pd.read_csv('WA_Fn-UseC_-Telco-Customer-Churn.csv')

tabela_cista = tabela.copy()
tabela_cista['TotalCharges'] = pd.to_numeric(tabela_cista['TotalCharges'], errors='coerce')
tabela_cista['TotalCharges'] = tabela_cista['TotalCharges'].fillna(tabela_cista['TotalCharges'].median())

enkoder = LabelEncoder()
for kolona in tabela_cista.select_dtypes(include=['object']).columns:
    tabela_cista[kolona] = enkoder.fit_transform(tabela_cista[kolona])

ulazni_podaci = tabela_cista[kolone]
tabela['Rizik'] = model.predict_proba(ulazni_podaci)[:, 1]
tabela['Ocekivani_Gubitak'] = tabela['MonthlyCharges'] * 12 * tabela['Rizik']
tabela['Usteda'] = tabela['Ocekivani_Gubitak'] - (tabela['MonthlyCharges'] * 0.20 * 12)

def kada_otici(tenure):
    if tenure <= 12:
        return "Za 1-3 mjeseca"
    elif tenure <= 24:
        return "Za 3-6 mjeseci"
    elif tenure <= 48:
        return "Za 6-12 mjeseci"
    else:
        return "Dugoročni korisnik"

def preporuka(rizik):
    if rizik > 0.7:
        return "🔴 Hitno — Ponudi 20% popust"
    elif rizik > 0.5:
        return "🟡 Pošalji personalizovanu ponudu"
    else:
        return "🟢 Redovna komunikacija"

tabela['Kada_otici'] = tabela['tenure'].apply(kada_otici)
tabela['Preporuka'] = tabela['Rizik'].apply(preporuka)

explainer = shap.TreeExplainer(model)
shap_vrijednosti = explainer.shap_values(ulazni_podaci)

st.set_page_config(
    page_title="Churn Predikcija | Andrea Marković",
    layout="wide",
    page_icon="💜"
)

st.markdown("""
    <style>
    /* Pozadina */
    .stApp { background-color: #0d0221; }
    .block-container { background-color: #0d0221; }
    
    /* Naslovi */
    h1 { color: #ec4899 !important; font-size: 2.8rem !important; letter-spacing: 2px; }
    h2 { color: #c77dff !important; }
    h3 { color: #f472b6 !important; }
    
    /* Tekst */
    p, label, .stCaption { color: #e2e8f0 !important; }
    
    /* Tabovi */
    .stTabs [data-baseweb="tab-list"] { 
        gap: 8px; 
        background-color: #1a0533;
        padding: 8px;
        border-radius: 12px;
    }
    .stTabs [data-baseweb="tab"] { 
        background-color: #2d1b4e;
        color: #e2e8f0 !important;
        border-radius: 8px;
        padding: 8px 24px;
        font-weight: bold;
        border: 1px solid #6b21a8;
    }
    .stTabs [aria-selected="true"] { 
        background: linear-gradient(135deg, #ec4899, #a855f7) !important;
        color: white !important;
        border: none !important;
    }
    
    /* Slider */
    .stSlider [data-baseweb="slider"] { color: #ec4899; }
    
    /* Multiselect */
    .stMultiSelect [data-baseweb="tag"] { background-color: #ec4899 !important; }
    
    /* Dataframe */
    .stDataFrame { border: 1px solid #6b21a8; border-radius: 8px; }
    
    /* Metrike */
    [data-testid="metric-container"] {
        background-color: #1e0a3c;
        border: 1px solid #6b21a8;
        border-radius: 12px;
        padding: 16px;
    }
    [data-testid="stMetricValue"] { color: #ec4899 !important; font-size: 2rem !important; }
    [data-testid="stMetricLabel"] { color: #c77dff !important; }
    [data-testid="stMetricDelta"] { color: #f472b6 !important; }

    /* Input */
    .stTextInput input { 
        background-color: #1e0a3c !important; 
        color: white !important;
        border: 1px solid #6b21a8 !important;
        border-radius: 8px !important;
    }
    
    /* Divider */
    hr { border-color: #6b21a8 !important; }
    </style>
""", unsafe_allow_html=True)

st.markdown("""
    <div style='text-align: center; padding: 20px 0;'>
        <h1>✨ Churn Predikcija ✨</h1>
        <p style='color: #c77dff; font-size: 1.1rem;'>Ko će nas napustiti?</p>
        <p style='color: #94a3b8; font-size: 0.9rem;'>Andrea Marković  |  23/073  |  Informacioni sistemi za podršku odlučivanju  |  2026</p>
    </div>
""", unsafe_allow_html=True)

st.markdown("---")

kolona1, kolona2 = st.columns([1, 2])
with kolona1:
    minimalni_rizik = st.slider("Minimalni rizik (%)", 0, 100, 50)
with kolona2:
    tip_ugovora = st.multiselect(
        "Tip ugovora",
        options=tabela['Contract'].unique(),
        default=tabela['Contract'].unique()
    )

filtrirani_korisnici = tabela[
    (tabela['Rizik'] >= minimalni_rizik / 100) &
    (tabela['Contract'].isin(tip_ugovora))
]

st.markdown("---")

kolona1, kolona2, kolona3, kolona4 = st.columns(4)
kolona1.metric("Ukupno korisnika", len(tabela))
kolona2.metric("Rizičnih korisnika", len(filtrirani_korisnici))
kolona3.metric("Prosječni rizik", f"{filtrirani_korisnici['Rizik'].mean():.1%}")
kolona4.metric("Očekivani gubitak", f"{filtrirani_korisnici['Ocekivani_Gubitak'].sum():,.0f}€")

st.markdown("---")

visoko = len(filtrirani_korisnici[filtrirani_korisnici['Rizik'] > 0.7])
srednje = len(filtrirani_korisnici[(filtrirani_korisnici['Rizik'] > 0.5) & (filtrirani_korisnici['Rizik'] <= 0.7)])
nisko = len(filtrirani_korisnici[filtrirani_korisnici['Rizik'] <= 0.5])

k1, k2, k3 = st.columns(3)
k1.error(f"🔴 Visoki rizik (>70%) — {visoko} korisnika")
k2.warning(f"🟡 Srednji rizik (50-70%) — {srednje} korisnika")
k3.success(f"🟢 Niski rizik (<50%) — {nisko} korisnika")

st.markdown("---")

tab1, tab2, tab3, tab4 = st.tabs(["Lista korisnika", "SHAP Analiza", "Survival Analysis", "ROI Kalkulacija"])

with tab1:
    st.subheader("Lista rizičnih korisnika")
    st.caption("Sortirana po riziku — najrizičniji korisnici su na vrhu")

    pretraga = st.text_input("Pretraži korisnika po ID-u", "")

    prikaz_tabele = filtrirani_korisnici[['customerID', 'Contract', 'tenure', 'MonthlyCharges', 'Rizik', 'Ocekivani_Gubitak', 'Kada_otici', 'Preporuka']].copy()
    prikaz_tabele['Rizik'] = prikaz_tabele['Rizik'].apply(lambda x: f"{x:.1%}")
    prikaz_tabele['Ocekivani_Gubitak'] = prikaz_tabele['Ocekivani_Gubitak'].apply(lambda x: f"{x:.0f}€")
    prikaz_tabele = prikaz_tabele.sort_values('Rizik', ascending=False)

    if pretraga:
        prikaz_tabele = prikaz_tabele[prikaz_tabele['customerID'].str.contains(pretraga.upper())]

    st.dataframe(prikaz_tabele, use_container_width=True)

    st.markdown("---")
    st.subheader("Preporuke za zadržavanje")
    st.error("🔴  Rizik > 70% — Hitno kontaktirati i ponuditi 20% popust")
    st.warning("🟡  Rizik 50-70% — Poslati personalizovanu ponudu")
    st.success("🟢  Rizik < 50% — Redovna komunikacija je dovoljna")

with tab2:
    st.subheader("SHAP Analiza — Zašto je korisnik rizičan?")
    st.caption("Izaberi korisnika da vidiš koji faktori utiču na njegov rizik")

    izabrani_korisnik = st.selectbox("Izaberi korisnika", filtrirani_korisnici['customerID'].values[:50])
    indeks_korisnika = tabela[tabela['customerID'] == izabrani_korisnik].index[0]

    rizik_korisnika = tabela.loc[indeks_korisnika, 'Rizik']
    preporuka_korisnika = preporuka(rizik_korisnika)
    kada_korisnika = tabela.loc[indeks_korisnika, 'Kada_otici']

    k1, k2, k3 = st.columns(3)
    k1.metric("Rizik od odlaska", f"{rizik_korisnika:.1%}")
    k2.metric("Procjena odlaska", kada_korisnika)
    k3.metric("Preporuka", preporuka_korisnika)

    st.progress(int(rizik_korisnika * 100))

    if rizik_korisnika > 0.7:
        st.error(f"Ovom korisniku preporučujemo: Hitno ponuditi 20% popust!")
    elif rizik_korisnika > 0.5:
        st.warning(f"Ovom korisniku preporučujemo: Poslati personalizovanu ponudu")
    else:
        st.success(f"Ovaj korisnik je stabilan — redovna komunikacija je dovoljna")

    st.markdown("---")

    grafik1, os1 = plt.subplots(figsize=(10, 4))
    grafik1.patch.set_facecolor('#1e0a3c')
    os1.set_facecolor('#1e0a3c')
    shap.waterfall_plot(
        shap.Explanation(
            values=shap_vrijednosti[indeks_korisnika],
            base_values=explainer.expected_value,
            feature_names=kolone
        ), show=False
    )
    st.pyplot(grafik1)
    st.info("Crvene trake povećavaju rizik od odlaska  |  Plave trake smanjuju rizik od odlaska")

with tab3:
    st.subheader("Survival Analysis — Kada korisnici odlaze?")
    st.caption("Kaplan-Meier grafik pokazuje vjerovatnoću ostanka korisnika kroz vrijeme")

    grafik2, os2 = plt.subplots(figsize=(10, 4))
    grafik2.patch.set_facecolor('#1e0a3c')
    os2.set_facecolor('#1e0a3c')
    survival_model.plot_survival_function(ax=os2, color='#ec4899')
    os2.set_title("Kaplan-Meier — Vjerovatnoća ostanka korisnika", fontsize=14, color='white')
    os2.set_xlabel("Broj mjeseci", color='white')
    os2.set_ylabel("Vjerovatnoća ostanka", color='white')
    os2.tick_params(colors='white')
    os2.grid(True, alpha=0.3, color='#6b21a8')
    st.pyplot(grafik2)

    st.markdown("---")
    k1, k2 = st.columns(2)
    k1.error("Novi korisnici (0-12 mj.) su NAJRIZIČNIJI!")
    k2.success("Korisnici sa 48+ mjeseci su stabilni")

with tab4:
    st.subheader("ROI Kalkulacija — Isplati li se davati popuste?")
    st.caption("Računamo da li se finansijski isplati davati 20% popust rizičnim korisnicima")

    kolona1, kolona2, kolona3 = st.columns(3)
    kolona1.metric("Očekivani gubitak", f"{filtrirani_korisnici['Ocekivani_Gubitak'].sum():,.0f}€", "Ako ne reagujemo")
    kolona2.metric("Trošak kampanje", f"{(filtrirani_korisnici['MonthlyCharges'] * 0.20 * 12).sum():,.0f}€", "20% popust")
    kolona3.metric("Neto ušteda", f"{filtrirani_korisnici['Usteda'].sum():,.0f}€", "Ako zadržimo korisnike")
