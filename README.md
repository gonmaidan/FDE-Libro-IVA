# FDE-Libro-IVA

Motor LLM que extrae los datos de facturas de compra para el Libro IVA Compras de ARCA.

## Cómo correrlo en Google Colab

### 1. Conseguir una API key de Groq

Crear una clave gratuita en https://console.groq.com/keys

### 2. Cargar la clave en Colab

1. Abrir un notebook nuevo en https://colab.research.google.com
2. En la barra izquierda, tocar el ícono de la llave (Secretos).
3. Agregar un secreto con el nombre `GROQ_API_KEY` y pegar la clave en el valor.
4. Activar el acceso al notebook.

### 3. Ejecutar estas celdas en orden

Clonar el repositorio

```
!git clone https://github.com/gonmaidan/FDE-Libro-IVA.git
%cd FDE-Libro-IVA
```

Instalación

```
!pip install -q -r requirements.txt
```

Cargar la clave

```
import os
from google.colab import userdata
os.environ["GROQ_API_KEY"] = userdata.get("GROQ_API_KEY")
```

Correr el motor

```
!python src/motor.py
```

Procesa 5 consultas de prueba y muestra el resultado de cada una, la tabla de medición y la comparación con las metas.
