from flask import Flask, request, render_template, redirect, url_for,Response
import joblib
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import pandas as pd
import sys
sys.stdout.reconfigure(encoding='utf-8')  
# Inicializar a aplicação Flask
app = Flask(__name__)

# Carregar os modelos
modelo_cnn = load_model(r'C:/Users/NHANTUMBO/IA/models/model_agua.h5')
modelo_ml = joblib.load(r'C:/Users/NHANTUMBO/IA/models/model.joblib')

# Rota principal
@app.route('/')
def home():
    return render_template('index.html')


# Rota para a previsão baseada em dados fisico-químicos
@app.route('/predict_data', methods=['GET', 'POST'])
def predict_data():
    if request.method == 'POST':
        try:
            # Obter os valores do formulário
            variables = ['lat_gis', 'long_gis', 'gwl', 'pH', 'E.C', 'TDS', 'CO3', 'HCO3', 'Cl', 'F', 'NO3', 'SO4', 'Na', 'K', 'Ca', 'Mg', 'T.H', 'SAR', 'RSC_L']
            features = []
            missing_values = []

            for var in variables:
                value = request.form.get(var)
                if value:
                    features.append(float(value))
                else:
                    missing_values.append(var)
            
            if missing_values:
                raise ValueError(f'Missing value(s) for: {", ".join(missing_values)}')
            
            # Fazer a previsão
            prediction = modelo_ml.predict([features])
            return render_template('predict_data.html', prediction_text=f'A previsão da qualidade da água é: {prediction[0]}')
        except Exception as e:
            return render_template('predict_data.html', prediction_text=f'Ocorreu um erro ao fazer a previsão: {e}')
    return render_template('predict_data.html')

# Rota para a previsão baseada em imagens
@app.route('/predict_image', methods=['GET', 'POST'])
def predict_image():
    if request.method == 'POST':
        try:
            arquivo_imagem = request.files['imagem']
            imagem = cv2.imdecode(np.frombuffer(arquivo_imagem.read(), np.uint8), cv2.IMREAD_COLOR)
            imagem_redimensionada = cv2.resize(imagem, (150, 150)) / 255.0
            imagem_redimensionada = np.expand_dims(imagem_redimensionada, axis=0)

            predicao = modelo_cnn.predict(imagem_redimensionada)
            classe = "Potável" if predicao[0] > 0.5 else "Não potável"

            # Retornar a resposta com o cabeçalho correto para UTF-8
            return Response(
                render_template('predict_image.html', prediction_text=f'A imagem foi classificada como: {classe}'),
                content_type='text/html; charset=utf-8'
            )
        except Exception as e:
            return Response(
                render_template('predict_image.html', prediction_text=f'Ocorreu um erro ao classificar a imagem: {e}'),
                content_type='text/html; charset=utf-8'
            )
    return render_template('predict_image.html')


# Executar a aplicação Flask
if __name__ == "__main__":
    app.run(debug=True)
