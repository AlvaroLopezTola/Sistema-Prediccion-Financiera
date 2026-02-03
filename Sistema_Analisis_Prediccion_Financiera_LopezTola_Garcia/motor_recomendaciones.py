# motor_recomendaciones.py

import pandas as pd
import joblib

def generar_recomendaciones():
    # Cargar modelo
    modelo = joblib.load('modelo_riesgo_crediticio.pkl')

    # Nuevos clientes
    nuevos_clientes = pd.DataFrame({
        'ingresos': [2800, 6000, 1500],
        'deudas': [1300, 1200, 900],
        'historial_crediticio': [0.5, 0.9, 0.2]
    })

    # Predicciones
    scores_riesgo = modelo.predict_proba(nuevos_clientes)[:, 1]

    # Recomendaciones
    recomendaciones = []
    for score in scores_riesgo:
        if score > 0.7:
            recomendaciones.append("❌ No recomendar crédito")
        elif score > 0.4:
            recomendaciones.append("⚠️ Revisar manualmente")
        else:
            recomendaciones.append("✅ Crédito recomendado")

    nuevos_clientes['riesgo'] = scores_riesgo
    nuevos_clientes['recomendacion'] = recomendaciones

    print("\n--- Motor de Recomendaciones ---\n")
    print(nuevos_clientes)

if __name__ == "__main__":
    generar_recomendaciones()

