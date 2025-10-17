# 1. Importar as bibliotecas necessárias
from flask import Flask, request, jsonify
import joblib
import numpy as np
import pandas as pd

# 2. Criar a instância do Flask
app = Flask(__name__)

# 3. Carregar o modelo (fazemos isso uma vez quando o app inicia)
model = joblib.load('modelo_regressao_notas.joblib')
print("Modelo carregado com sucesso!")

# 4. Definir a ordem correta das features (MUITO IMPORTANTE)
# A ordem DEVE ser a mesma usada no treinamento
feature_order = [
    'absence_days',
    'weekly_self_study_hours',
    'history_score',
    'physics_score',
    'chemistry_score',
    'biology_score',
    'english_score',
    'geography_score'
]

# 5. Criar a rota (endpoint) da API para previsões
@app.route('/predict', methods=['POST'])
def predict():
    """
    Recebe dados de um aluno em formato JSON e retorna a previsão da nota de matemática.
    """
    try:
        # Pega os dados enviados na requisição (formato JSON)
        data = request.get_json()

        # Converte os dados recebidos em uma lista na ordem correta
        features_list = [data[feature] for feature in feature_order]

        # Converte a lista para um array 2D do numpy, que é o formato que o modelo espera
        # O reshape(1, -1) é necessário porque estamos prevendo para uma única amostra
        features_array = np.array(features_list).reshape(1, -1)

        # Faz a previsão usando o modelo carregado
        prediction = model.predict(features_array)

        # Retorna a previsão como uma resposta JSON
        return jsonify({
            'predicted_math_score': round(prediction[0], 2)
        })

    except Exception as e:
        # Se algo der errado (ex: dados faltando), retorna uma mensagem de erro
        return jsonify({
            'error': str(e)
        }), 400

# 6. Rodar o aplicativo
if __name__ == '__main__':
    # O host='0.0.0.0' torna o servidor acessível na sua rede local
    app.run(host='0.0.0.0', port=5000, debug=True)