from flask import Flask, render_template, request, redirect, url_for, send_from_directory
import pandas as pd
import joblib
import os
from datetime import datetime
import shap
import matplotlib.pyplot as plt
import numpy as np

app = Flask(__name__)
UPLOAD_FOLDER = "resultados"
SHAP_FOLDER = "static"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(SHAP_FOLDER, exist_ok=True)

MODELO_PATH = "modelo_riesgo_crediticio.pkl"
CAMPOS = ['ingresos', 'deudas', 'historial_crediticio']

modelo = joblib.load(MODELO_PATH)
explainer = shap.LinearExplainer(modelo, masker=np.zeros((1, len(CAMPOS))))
últimos_datos = pd.DataFrame()

def recomendar_credito(df):
    scores = modelo.predict_proba(df)[:, 1]
    recomendaciones = []
    for score in scores:
        if score > 0.7:
            recomendaciones.append("No recomendar crédito")
        elif score > 0.4:
            recomendaciones.append("Revisar manualmente")
        else:
            recomendaciones.append("Crédito recomendado")
    df['riesgo'] = scores
    df['recomendacion'] = recomendaciones
    return df

def generar_explicacion(fila_shap):
    contribuciones = list(zip(fila_shap.feature_names, fila_shap.values))
    mayor = max(contribuciones, key=lambda x: abs(x[1]))
    nombre, impacto = mayor
    sentido = "positivo" if impacto > 0 else "negativo"
    return f"La variable '{nombre}' tuvo el mayor impacto {sentido} ({impacto:.2f}) en la predicción."

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/formulario')
def formulario():
    return render_template('formulario.html')

@app.route('/resultado', methods=['POST'])
def resultado():
    global últimos_datos
    ingresos = float(request.form['ingresos'])
    deudas = float(request.form['deudas'])
    historial = float(request.form['historial'])
    df = pd.DataFrame([[ingresos, deudas, historial]], columns=CAMPOS)
    resultado = recomendar_credito(df)
    últimos_datos = resultado.copy()
    return render_template('resultado.html', datos=resultado)

@app.route('/csv', methods=['GET', 'POST'])
def subir_csv():
    global últimos_datos
    if request.method == 'POST':
        archivo = request.files['archivo']
        if archivo:
            df = pd.read_csv(archivo)
            df = df[CAMPOS]
            resultado = recomendar_credito(df)
            últimos_datos = resultado.copy()
            nombre_archivo = f"resultado_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
            resultado.to_csv(os.path.join(UPLOAD_FOLDER, nombre_archivo), index=False)
            return render_template('resultado.html', datos=resultado)
    return render_template('subir_csv.html')

@app.route('/demo')
def demo():
    global últimos_datos
    datos_demo = {
        'ingresos': [1200, 3000, 1500],
        'deudas': [500, 1200, 800],
        'historial_crediticio': [0.6, 0.8, 0.3]
    }
    df_demo = pd.DataFrame(datos_demo)
    resultado = recomendar_credito(df_demo)
    últimos_datos = resultado.copy()
    nombre_archivo = f"demo_{datetime.now().strftime('%Y-%m-%d_%H-%M-%S')}.csv"
    resultado.to_csv(os.path.join(UPLOAD_FOLDER, nombre_archivo), index=False)
    return render_template('demo.html', resultados=resultado, archivo=nombre_archivo)

@app.route('/historial')
def historial():
    archivos = os.listdir(UPLOAD_FOLDER)
    archivos.sort(reverse=True)
    return render_template('historial.html', archivos=archivos)

@app.route('/descargar_csv/<filename>')
def descargar_csv(filename):
    return send_from_directory(UPLOAD_FOLDER, filename, as_attachment=True)

@app.route('/explicacion/<int:cliente_id>')
def explicacion(cliente_id):
    global últimos_datos
    cliente = últimos_datos.iloc[[cliente_id]][CAMPOS]
    shap_values = explainer(cliente)
    imagen = f"explicacion_{cliente_id}.png"
    plt.clf()
    shap.plots.waterfall(shap_values[0], show=False)
    plt.savefig(os.path.join(SHAP_FOLDER, imagen), bbox_inches='tight')
    explicacion_texto = generar_explicacion(shap_values[0])
    return render_template('explicacion.html', cliente_id=cliente_id, imagen=imagen, explicacion=explicacion_texto)

@app.route('/comparar/<int:id1>/<int:id2>')
def comparar(id1, id2):
    global últimos_datos
    c1 = últimos_datos.iloc[id1]
    c2 = últimos_datos.iloc[id2]
    shap_vals = explainer(últimos_datos[CAMPOS])
    img1 = f"comparativa_{id1}.png"
    img2 = f"comparativa_{id2}.png"
    plt.clf()
    shap.plots.waterfall(shap_vals[id1], show=False)
    plt.savefig(os.path.join(SHAP_FOLDER, img1), bbox_inches='tight')
    plt.clf()
    shap.plots.waterfall(shap_vals[id2], show=False)
    plt.savefig(os.path.join(SHAP_FOLDER, img2), bbox_inches='tight')
    exp1 = generar_explicacion(shap_vals[id1])
    exp2 = generar_explicacion(shap_vals[id2])
    return render_template('comparativa.html', id1=id1, id2=id2, c1=c1, c2=c2, img1=img1, img2=img2, exp1=exp1, exp2=exp2)

@app.route('/comparar_personalizado')
def comparar_personalizado():
    id1 = int(request.args.get("id1"))
    id2 = int(request.args.get("id2"))
    return redirect(url_for("comparar", id1=id1, id2=id2))

@app.route('/dashboard')
def dashboard():
    global últimos_datos
    total = len(últimos_datos)
    if total == 0:
        return render_template('dashboard.html', total=0)
    porcentaje_bajo = (últimos_datos['recomendacion'] == "Crédito recomendado").sum() / total * 100
    porcentaje_alto = (últimos_datos['recomendacion'] == "No recomendar crédito").sum() / total * 100
    riesgo_medio = últimos_datos['riesgo'].mean()
    return render_template('dashboard.html', total=total, porcentaje_bajo=porcentaje_bajo, porcentaje_alto=porcentaje_alto, riesgo_medio=riesgo_medio)

if __name__ == "__main__":
    app.run(debug=True)

