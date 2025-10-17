# Previsão de Notas de Matemática com Regressão Linear e API Flask

Este projeto foi desenvolvido como parte do exercício da disciplina de Fundamentos e Técnicas em Ciência de Dados (FTCD). O objetivo é construir um modelo de Machine Learning capaz de prever a nota de matemática de um estudante (`math_score`) com base em diversas variáveis acadêmicas e demográficas. O modelo treinado é, em seguida, exposto através de uma API RESTful utilizando o framework Flask.

## 🚀 Funcionalidades

- **Análise e Treinamento:** Um Jupyter Notebook (`analise_modelo.ipynb`) detalha a exploração dos dados, o treinamento do modelo de Regressão Linear e sua avaliação.
- **Modelo Persistido:** O modelo treinado é salvo no arquivo `modelo_regressao_notas.joblib` para ser reutilizado.
- **API de Previsão:** Um servidor web Flask (`app.py`) carrega o modelo e expõe um endpoint `/predict` para fazer previsões em tempo real.

## 🛠️ Tecnologias Utilizadas

- **Linguagem:** Python 3
- **Análise de Dados:** Pandas, NumPy
- **Machine Learning:** Scikit-learn
- **Servidor Web:** Flask
- **Serialização do Modelo:** Joblib
- **Visualização de Dados:** Matplotlib, Seaborn (no notebook)
