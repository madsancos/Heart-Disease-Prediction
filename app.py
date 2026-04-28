import streamlit as st
import pandas as pd
import numpy as np
import joblib

# SAYFA AYARLARI

st.set_page_config(
    page_title="Kalp Hastalığı Risk Tahmini", 
    page_icon="❤️", 
    layout="wide"
)

# MODELİ VE ÖZELLİK LİSTESİNİ YÜKLEME

@st.cache_resource
def load_model():
    model = joblib.load("heart_model.pkl")
    feature_columns = joblib.load("feature_columns.pkl")
    return model, feature_columns

model, feature_columns = load_model()

# BAŞLIK VE AÇIKLAMA

st.title("❤️ Kalp Hastalığı Risk Tahmin Sistemi")
st.markdown("Hasta sağlık verilerini kullanarak kalp hastalığı riskini analiz edin.")

# YAN MENÜ (SIDEBAR) GİRİŞLERİ

st.sidebar.header("Hasta Sağlık Bilgileri")

def evet_hayir(label):
    secim = st.sidebar.selectbox(label, ["Hayır", "Evet"])
    return 1 if secim == "Evet" else 0

def user_input():
    data = {
        'HighBP': evet_hayir('Yüksek Tansiyonunuz var mı?'),
        'HighChol': evet_hayir('Yüksek Kolesterolünüz var mı?'),
        'CholCheck': evet_hayir('Düzenli kolesterol ölçümü yapıyor musunuz?'),
        'BMI': st.sidebar.slider('BMI (Vücut Kitle İndeksi)', 10.0, 60.0, 25.0),
        'Smoker': evet_hayir('Sigara kullanıyor musunuz?'),
        'Stroke': evet_hayir('Daha önce inme geçirdiniz mi?'),
        'Diabetes': evet_hayir('Diyabetiniz var mı?'),
        'PhysActivity': evet_hayir('Düzenli fiziksel aktivite yapıyor musunuz?'),
        'Fruits': evet_hayir('Meyve tüketiyor musunuz?'),
        'Veggies': evet_hayir('Sebze tüketiyor musunuz?'),
        'HvyAlcoholConsump': evet_hayir('Aşırı alkol tüketiyor musunuz?'),
        'AnyHealthcare': evet_hayir('Sağlık güvenceniz var mı?'),
        'NoDocbcCost': evet_hayir('Maliyet nedeniyle doktora gidememe durumunuz oldu mu?'),
        'GenHlth': st.sidebar.slider('Genel Sağlık Durumu (1=Çok İyi, 5=Kötü)', 1, 5, 3),
        'MentHlth': st.sidebar.slider('Son 30 günde ruh sağlığı kötü gün sayısı', 0, 30, 0),
        'PhysHlth': st.sidebar.slider('Son 30 günde fiziksel sağlık kötü gün sayısı', 0, 30, 0),
        'DiffWalk': evet_hayir('Yürüme zorluğunuz var mı?'),
    }
    
    # Cinsiyet

    data['Sex'] = 1 if st.sidebar.radio('Cinsiyetiniz', ["Kadın", "Erkek"]) == "Erkek" else 0
    
    # Yaş Menüsü

    yas_secenekleri = {
        "18-24": 1, "25-29": 2, "30-34": 3, "35-39": 4, 
        "40-44": 5, "45-49": 6, "50-54": 7, "55-59": 8, 
        "60-64": 9, "65-69": 10, "70-74": 11, "75-79": 12, "80+": 13
    }
    secilen_yas = st.sidebar.selectbox("Yaş Aralığınızı Seçin:", list(yas_secenekleri.keys()))
    data['Age'] = yas_secenekleri[secilen_yas]
    
    # Eğitim ve Gelir

    data['Education'] = st.sidebar.slider('Eğitim Seviyesi (1=İlkokul, 6=Üniversite+)', 1, 6, 4)
    data['Income'] = st.sidebar.slider('Gelir Seviyesi (1=Çok Düşük, 8=Çok Yüksek)', 1, 8, 4)

    # DataFrame'e dönüştür

    df = pd.DataFrame([data])

    # Özellik Mühendisliği (Eğitimdeki mantıkla aynı)

    df['BMI_Age_Interaction'] = df['BMI'] * df['Age']
    df['Health_Risk_Ratio'] = df['GenHlth'] / (df['PhysHlth'] + 1)
    df['RiskScore'] = df['HighBP'] + df['HighChol'] + df['Smoker'] + df['Diabetes']
    df['LifestyleScore'] = df['PhysActivity'] + df['Fruits'] + df['Veggies']

    return df

# Veriyi al ve kolonları hizala

input_df = user_input()
input_df = input_df.reindex(columns=feature_columns, fill_value=0)

# TAHMİN BUTONU

if st.button("Risk Analizi Yap"):
    prob = model.predict_proba(input_df)[0][1]
    # Modelimizin optimal threshold değeri
    threshold = 0.6941 
    pred = int(prob >= threshold)
    
    st.subheader("Tahmin Sonucu")
    if pred == 1: 
        st.error(f"⚠️ Yüksek Risk (%{prob*100:.2f})")
    else: 
        st.success(f"✅ Düşük Risk (%{prob*100:.2f})")
    
    st.progress(float(prob))

# İMZA BLOĞU

st.markdown("---")
st.markdown(
    "<div style='text-align: center;'><strong>Serdar ÖNAL</strong><br>İnşaat Mühendisi & Yapay Zeka Uygulayıcısı</div>", 
    unsafe_allow_html=True
)
st.caption("AI/ML portfolyo projesi - XGBoost & Streamlit")