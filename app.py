import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.title('Предсказание стоимости аренды жилья')

st.header('Загрузка csv-файлов с предсказаниями')
upload_base = st.file_uploader('Базовая выборка', type=["csv"])
upload_new = st.file_uploader('Новая выборка', type=["csv"])

st.header('Сводная информация')
if upload_base is not None and upload_new is not None:
    baseline = pd.read_csv(upload_base)
    new = pd.read_csv(upload_new)

    st.subheader('Базовая выборка')
    st.caption('Описательная статистика')
    st.dataframe(baseline.describe())

    st.caption('Распределение стоимости аренды')
    chart_base = baseline['prediction'].value_counts(bins=20).sort_index()
    chart_base.index = chart_base.index.mid.round(0).astype(int)
    st.bar_chart(chart_base)

    
    st.subheader('Новая выборка')
    st.caption('Описательная статистика')
    st.dataframe(new.describe())

    st.caption('Распределение стоимости аренды')
    chart_new = new['prediction'].value_counts(bins=20).sort_index()
    chart_new.index = chart_new.index.mid.round(0).astype(int)
    st.bar_chart(chart_new)

    st.header('Отличие выборок')
    fig, ax = plt.subplots()
    sns.kdeplot(baseline['prediction'], label='Базовая выборка', ax=ax)
    sns.kdeplot(new['prediction'], label='Новая выборка', ax=ax)
    st.pyplot(fig)
    plt.close(fig)
   