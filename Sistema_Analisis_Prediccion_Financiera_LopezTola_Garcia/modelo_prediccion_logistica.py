# modelo_prediccion_logistica.py

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

def entrenar_modelo():
    # Cargar los datos
    df = pd.read_csv('clientes_credito.csv')

    # Separar variables predictoras y variable objetivo
    X = df[['ingresos', 'deudas', 'historial_crediticio']]
    y = df['riesgo_crediticio']

    # Dividir en entrenamiento y prueba
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # Entrenar modelo
    modelo = LogisticRegression()
    modelo.fit(X_train, y_train)

    # Guardar modelo
    joblib.dump(modelo, 'modelo_riesgo_crediticio.pkl')

    # Predicciones
    y_pred = modelo.predict(X_test)

    # Evaluación
    print("Reporte de clasificación:")
    print(classification_report(y_test, y_pred))

    # Matriz de confusión
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5,4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Riesgo', 'Riesgo'], yticklabels=['No Riesgo', 'Riesgo'])
    plt.xlabel('Predicción')
    plt.ylabel('Real')
    plt.title('Matriz de Confusión - Riesgo Crediticio')
    plt.tight_layout()
    plt.savefig('matriz_confusion_modelo.png')
    plt.show()

if __name__ == "__main__":
    entrenar_modelo()

