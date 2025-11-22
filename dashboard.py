import streamlit as st
import pandas as pd 
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.linear_model import LinearRegression

st.set_page_config(layout='wide')

df = pd.read_csv('supermarket_sales.csv', sep=';', decimal=',')

# Conversão de data para datetime e ordenação 
df['Date'] = pd.to_datetime(df['Date'])
df = df.sort_values(['Date'])

# Criação de colune de mês
df['Month'] = df['Date'].apply(lambda x: str(x.month) + '/' + str(x.year))
month = st.sidebar.selectbox('Mês', df['Month'].unique())

# Filtragem de dados
df_filtered = df[df['Month'] == month]

# Criação de colunas para o dashboard
col1, col2 = st.columns(2)
col3, col4, col5 = st.columns(3)

fig_date = px.bar(df_filtered, 
        x = 'Date', 
        y='Total', 
        color='City',
        title = 'Faturamento por Dia')
col1.plotly_chart(fig_date, use_container_width=True)

fig_prod = px.bar(df_filtered, 
        x='Total', 
        y='Product line', 
        color='City', 
        orientation='h',
        title='Faturamento por Produto',)
col2.plotly_chart(fig_prod, use_container_width=True)

city_total = df_filtered.groupby('City')[['Total']].sum().reset_index()

fig_city = px.bar(city_total,
        x='City',
        y='Total',
        title='Faturamento total por Filial')
col3.plotly_chart(fig_city, use_container_width=True)

fig_pay = px.pie(df_filtered, 
        values='Total', 
        names='Payment', 
        title='Faturamento por Forma de Pagamento')
col4.plotly_chart(fig_pay, use_container_width=True)

city_mean = df_filtered.groupby('City')[['Rating']].mean().reset_index()
fig_rating = px.bar(city_mean,
        x='City',
        y='Rating',
        title='Avaliação')
col5.plotly_chart(fig_rating, use_container_width=True)

st.subheader("🤖 Previsão de Vendas (Machine Learning)")

# Agrupando o total por Data
daily_sales = df.groupby('Date')[['Total']].sum().reset_index()
daily_sales = daily_sales.sort_values('Date')

# Criando coluna de dias desde a primeira venda, transformando as datas em dias sequencias (0, 1, 4, 5, ...)
daily_sales['Day_Ordinal'] = (daily_sales['Date'] - daily_sales['Date'].min()).dt.days 

# Treinando a Inteligencia Artifical 
x = daily_sales[['Day_Ordinal']]
y = daily_sales['Total']

model = LinearRegression()
model.fit(x, y)

# Realizar a previsão dos próximos 7 dias
future_days_count = 7
last_day_ordinal = daily_sales['Day_Ordinal'].max()

# Criar os dias futuros matemáticos 
future_x = np.array(range(last_day_ordinal + 1, last_day_ordinal + future_days_count + 1)).reshape(-1, 1)

# Realizar a previsão
predicated_sales = model.predict(future_x)

# formatar as datas fututuras 
futura_dates = [daily_sales['Date'].max() + pd.Timedelta(days=i) for i in range(1, future_days_count + 1)]

fig = go.Figure()

fig.add_trace(go.Scatter(
        x=daily_sales['Date'], 
        y=daily_sales['Total'], 
        name='Vendas Reais', 
        line=dict(color='blue')))

fig.add_trace(go.Scatter(
        x=futura_dates,
        y=predicated_sales, 
        name='Previsão (7 Dias)', 
        line=dict(color='red', dash='dash')))

fig.update_layout(
        title='Previsão de Vendas', 
        xaxis_title='Data', 
        yaxis_title='faturamento', 
        hovermode='x unified')

st.plotly_chart(fig, use_container_width=True)

slope = model.coef_[0]
trend = 'Crescimento 📈' if slope > 0 else 'Queda 📉'
st.info(f'O modelo detectou uma tendência diária de: {trend} (R$ {slope:.2f}/dia)')

