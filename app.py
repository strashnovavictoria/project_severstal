import streamlit as st
import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, dendrogram
import matplotlib.pyplot as plt
from sklearn.metrics import (
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)
from sklearn.cluster import AgglomerativeClustering
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.title("Кластеризация в металлургии")
st.markdown("Загрузите файл.")

uploaded_file = st.file_uploader("Выберите файл CSV", type="csv")

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)
    st.write("Превью данных:")
    st.dataframe(df.head())

    # Попытка приводить строки к float там, где возможно
    for c in df.columns:
        if df[c].dtype == 'object':
            try:
                df[c] = df[c].str.replace(',', '.').str.replace('\xa0', '').astype(float)
            except Exception:
                pass

    # Безопасное удаление колонок, если они есть
    cols_to_drop = ["Базовая ЕИ", "VID_PROD_GP", "Номер Z-конфигурации"]
    df.drop(columns=[col for col in cols_to_drop if col in df.columns], inplace=True)

    st.dataframe(df.head())
    st.write(df.dtypes)

    numeric_cols = df.select_dtypes(include=['float', 'int']).columns.tolist()
    cat_cols = df.select_dtypes(include=['object', 'category']).columns.tolist()

    selected_numeric = st.multiselect(
        "Выберите числовые столбцы для анализа",
        numeric_cols,
        default=numeric_cols[:2]
    )
    selected_cat = st.multiselect(
        "Выберите категориальные столбцы для анализа",
        cat_cols
    )

    if not selected_numeric and not selected_cat:
        st.warning("Пожалуйста, выберите хотя бы один признак для анализа.")
        st.stop()

    # Препроцессинг
    numeric_imputer = SimpleImputer(strategy='mean')
    numeric_scaler = StandardScaler()
    cat_imputer = SimpleImputer(strategy='most_frequent')
    cat_encoder = OneHotEncoder(sparse=False, handle_unknown='ignore')

    if selected_numeric:
        X_numeric = numeric_imputer.fit_transform(df[selected_numeric])
        X_numeric = numeric_scaler.fit_transform(X_numeric)
    else:
        X_numeric = np.empty((len(df), 0))

    if selected_cat:
        X_cat = cat_imputer.fit_transform(df[selected_cat])
        X_cat = cat_encoder.fit_transform(X_cat)
    else:
        X_cat = np.empty((len(df), 0))

    X = np.hstack([X_numeric, X_cat])

    method = st.selectbox(
        "Метод кластеризации",
        options=["ward", "complete", "average", "single"],
        index=0
    )

    # Для sklearn 1.0 и linkage=ward affinity должна быть 'euclidean'
    if method == "ward":
        affinity = "euclidean"
        st.info("При методе 'ward' метрика расстояния принудительно установлена в 'euclidean'.")
    else:
        affinity = st.selectbox(
            "Метрика расстояния",
            options=["euclidean", "cosine", "correlation"],
            index=0
        )

    n_clusters = st.slider(
        "Количество кластеров",
        min_value=2,
        max_value=10,
        value=3
    )

    clustering = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage=method,
        affinity=affinity
    )
    labels = clustering.fit_predict(X)

    # Построение дендрограммы на основе X
    Z = linkage(X, method=method, metric=affinity)
    fig, ax = plt.subplots(figsize=(10, 5))
    dendrogram(Z, ax=ax)
    ax.set_title("Дендрограмма")
    ax.set_xlabel("Образцы")
    ax.set_ylabel("Расстояние")
    st.pyplot(fig)

    if X.shape[1] >= 2:
        fig2, ax2 = plt.subplots(figsize=(8, 6))
        scatter = ax2.scatter(X[:, 0], X[:, 1], c=labels, cmap='viridis', s=50)
        ax2.set_xlabel(selected_numeric[0] if selected_numeric else 'Признак 1')
        ax2.set_ylabel(selected_numeric[1] if len(selected_numeric) > 1 else 'Признак 2')
        ax2.set_title("Визуализация кластеров")
        legend1 = ax2.legend(*scatter.legend_elements(), title="Кластеры")
        ax2.add_artist(legend1)
        st.pyplot(fig2)
    else:
        st.write("Для визуализации кластеров выберите минимум два числовых признака.")




    silhouette = silhouette_score(X, labels)
    calinski = calinski_harabasz_score(X, labels)
    davies = davies_bouldin_score(X, labels)

    st.write(f"Метод кластеризации: {method}")
    st.write(f"Метрика расстояния: {affinity}")
    st.write(f"Количество кластеров: {n_clusters}")
    st.write(f"Индекс силуэта(больше лучше): {silhouette:.2f}")
    st.write(f"Индекс Кальински–Харабаса(больше лучше): {calinski:.2f}")
    st.write(f"Индекс Дэвиса–Булдина(меньше лучше): {davies:.2f}")

