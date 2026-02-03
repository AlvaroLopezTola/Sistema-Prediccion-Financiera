PROYECTO: IA PARA PREDICCIÓN DE RIESGO CREDITICIO
--------------------------------------------------

Este proyecto implementa un sistema de análisis financiero que predice el riesgo crediticio de clientes bancarios
y genera una recomendación automática sobre si otorgar o no un crédito, utilizando Machine Learning con Python.

ESTRUCTURA DEL PROYECTO
------------------------

IA_Banca_RiesgoCredito/
├── Hito1_Definicion_Proyecto/
│   ├── datos_alpha.py
│   ├── requeriments.txt
│   ├── clientes_credito.csv
│   ├── regresion_lineal.ipynb
│   ├── definicion_del_proyecto.pdf
│   ├── esquema_base_datos.sql
│   └── arquitectura_sistema.png
│
├── Hito2_Modelado_Recomendaciones/
│   ├── modelo_prediccion_logistica.py
│   ├── motor_recomendaciones.py
│   ├── modelo_riesgo_crediticio.pkl
│   ├── validacion_modelo.png
│   ├── documento_avances_hito2.docx
│   └── flujo_interfaz_esquema.png
│
├── Hito3_EntregaFinal/
│   ├── main.py
│   └── (se completará en la fase final)
│
└── README.txt

REQUISITOS
----------

- Python 3.8 o superior
- Se recomienda crear un entorno virtual:
    python -m venv gsi
    source gsi/bin/activate  (Linux/macOS) o gsi\Scripts\activate (Windows)

- Instalar dependencias necesarias:
    pip install pandas numpy matplotlib seaborn scikit-learn joblib

- Exportar dependencias si se desea:
    pip freeze > requirements.txt

CÓMO PROBAR EL SISTEMA PASO A PASO
----------------------------------

1. Obtener Datos (Opcional)
---------------------------
Puedes usar el script datos_alpha.py si deseas obtener datos de mercado reales:
    python Hito1_Definicion_Proyecto/datos_alpha.py

2. Entrenar y Validar el Modelo
-------------------------------
Ejecuta el modelo mejorado para predecir riesgo crediticio:
    python Hito2_Modelado_Recomendaciones/modelo_prediccion_logistica.py

Esto:
- Entrena el modelo con clientes_credito.csv.
- Muestra métricas de precisión.
- Guarda modelo_riesgo_crediticio.pkl.
- Genera el gráfico validacion_modelo.png.

3. Ejecutar Motor de Recomendaciones
------------------------------------
Una vez entrenado el modelo, puedes ejecutar recomendaciones:
    python Hito2_Modelado_Recomendaciones/motor_recomendaciones.py

Este script evalúa clientes definidos en el propio código.

4. Usar el Sistema Integrado (main.py)
--------------------------------------
Para usar el sistema completo con entrada manual o por CSV:
    python Hito3_EntregaFinal/main.py

Este script permite:
- Introducir datos de clientes por teclado o CSV.
- Calcular el score de riesgo y generar una recomendación.
- Mostrar los resultados y exportarlos a recomendaciones_resultado.csv

ARCHIVOS CLAVE
--------------

- clientes_credito.csv: datos simulados.
- modelo_prediccion_logistica.py: entrenamiento y validación.
- modelo_riesgo_crediticio.pkl: modelo entrenado.
- motor_recomendaciones.py: recomendaciones simples.
- main.py: sistema completo con entrada interactiva y por archivo.
- validacion_modelo.png: gráfico de validación.
- flujo_interfaz_esquema.png: diseño de interfaz.
- documento_avances_hito2.docx: resumen de avances.
- regresion_lineal.ipynb: desarrollo inicial del Hito 1.

PRÓXIMOS PASOS (HITO 3)
------------------------

- Crear una interfaz gráfica o web (CLI, Flask o Jupyter).
- Integrar modelo y recomendaciones en un entorno usable.
- Validar el sistema con datos reales o simulados.
- Añadir conexión a base de datos o almacenamiento.
- Generar documentación final, presentación y labbook completo.

AUTORES
-------
Álvaro García Martínez y Álvaro López-Tola Rodríguez

ÚLTIMA ACTUALIZACIÓN: Abril de 2025

