
import pandas as pd
import joblib
import os
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns

MODELO_PATH = 'modelo_riesgo_crediticio.pkl'
DATOS_ENTRENAMIENTO = 'clientes_credito.csv'

def entrenar_y_guardar_modelo():
    print("🔁 Entrenando modelo desde cero con", DATOS_ENTRENAMIENTO)
    df = pd.read_csv(DATOS_ENTRENAMIENTO)
    X = df[['ingresos', 'deudas', 'historial_crediticio']]
    y = df['riesgo_crediticio']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    modelo = LogisticRegression()
    modelo.fit(X_train, y_train)

    joblib.dump(modelo, MODELO_PATH)
    print("✅ Modelo guardado como", MODELO_PATH)

    y_pred = modelo.predict(X_test)
    print("\n📊 Métricas de Evaluación:")
    print(classification_report(y_test, y_pred))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5, 4))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['No Riesgo', 'Riesgo'], yticklabels=['No Riesgo', 'Riesgo'])
    plt.xlabel('Predicción')
    plt.ylabel('Real')
    plt.title('Matriz de Confusión')
    plt.tight_layout()
    plt.savefig('matriz_confusion_modelo.png')
    plt.close()
    print("📸 Matriz de confusión guardada como matriz_confusion_modelo.png")

def cargar_modelo():
    if not os.path.exists(MODELO_PATH):
        entrenar_y_guardar_modelo()
    return joblib.load(MODELO_PATH)

def hacer_recomendaciones(df_clientes, modelo):
    scores = modelo.predict_proba(df_clientes)[:, 1]
    recomendaciones = []

    for score in scores:
        if score > 0.7:
            recomendaciones.append("❌ No recomendar crédito")
        elif score > 0.4:
            recomendaciones.append("⚠️ Revisar manualmente")
        else:
            recomendaciones.append("✅ Crédito recomendado")

    df_clientes['riesgo'] = scores
    df_clientes['recomendacion'] = recomendaciones
    return df_clientes

def entrada_interactiva():
    print("🧾 Introduce los datos del nuevo cliente:")
    ingresos = float(input("Ingresos (€): "))
    deudas = float(input("Deudas (€): "))
    historial = float(input("Historial crediticio (0.0 a 1.0): "))
    return pd.DataFrame([{'ingresos': ingresos, 'deudas': deudas, 'historial_crediticio': historial}])

def cargar_csv():
    ruta = input("📄 Introduce el nombre del archivo CSV (ej: nuevos_clientes.csv): ")
    if not os.path.exists(ruta):
        print("❌ Archivo no encontrado.")
        exit(1)
    df = pd.read_csv(ruta)
    columnas_utiles = ['ingresos', 'deudas', 'historial_crediticio']
    df = df[columnas_utiles]
    return aplicar_rango(df)

def aplicar_rango(df):
    rango = input("Selecciona el rango de filas a visualizar (ej: 0-9 o ENTER para todos): ")
    if rango:
        try:
            inicio, fin = map(int, rango.split("-"))
            df = df.iloc[inicio:fin+1]
        except:
            print("⚠️ Rango inválido, se mostrarán todos los clientes.")
    return df

def main():
    print("\n🧠 SISTEMA DE PREDICCIÓN Y RECOMENDACIÓN DE RIESGO CREDITICIO\n")
    modelo = cargar_modelo()

    print("¿Cómo deseas introducir los datos?")
    print("1. Manual (teclado)")
    print("2. Desde archivo CSV")
    print("3. Usar archivo por defecto (clientes_credito.csv)")
    opcion = input("Selecciona una opción (1/2/3): ")

    if opcion == "1":
        df = entrada_interactiva()
    elif opcion == "2":
        df = cargar_csv()
    elif opcion == "3":
        df = pd.read_csv(DATOS_ENTRENAMIENTO)
        columnas_utiles = ['ingresos', 'deudas', 'historial_crediticio']
        df = df[columnas_utiles]
        df = aplicar_rango(df)
    else:
        print("❌ Opción no válida.")
        return

    resultado = hacer_recomendaciones(df, modelo)

    print("\n📊 RESULTADOS:\n")
    print(resultado)

    guardar = input("\n¿Deseas exportar el resultado a CSV? (s/n): ")
    if guardar.lower() == "s":
        resultado.to_csv("recomendaciones_resultado.csv", index=False)
        print("✅ Archivo guardado como recomendaciones_resultado.csv")

if __name__ == "__main__":
    main()
