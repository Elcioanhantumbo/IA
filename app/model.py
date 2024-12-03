import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib

# Carregar os dados
data = pd.read_csv('./data/water_quality_data.csv')

# Definir variáveis independentes (X) e dependentes (y)
X = data[['lat_gis', 'long_gis', 'gwl', 'pH', 'E.C', 'TDS', 'CO3', 'HCO3', 'Cl', 'F', 'NO3 ', 'SO4', 'Na', 'K', 'Ca', 'Mg', 'T.H', 'SAR', 'RSC_L']]
y = data['Classification']

# Dividir os dados em treinamento e teste
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Criar e treinar o modelo
model = RandomForestClassifier()
model.fit(X_train, y_train)

# Salvar o modelo treinado
joblib.dump(model, 'model.joblib')

# Fazer previsões com o conjunto de teste
y_pred = model.predict(X_test)

# Calcular as métricas
precision = precision_score(y_test, y_pred, average='weighted')  # Use 'weighted' para lidar com classes desbalanceadas
recall = recall_score(y_test, y_pred, average='weighted')
f1 = f1_score(y_test, y_pred, average='weighted')

# Exibir as métricas
print(f'Precisao: {precision:.2f}')
print(f'Recall: {recall:.2f}')
print(f'F1-score: {f1:.2f}')


