import json
import logging
import os
import time
from datetime import date
from enum import Enum

import openai
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, model_validator

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
log = logging.getLogger("motor")


# 1. CONTRATO DE DATOS

class TipoComprobante(str, Enum):
    factura_a = "001"
    nota_debito_a = "002"
    nota_credito_a = "003"
    factura_b = "006"
    nota_debito_b = "007"
    nota_credito_b = "008"
    factura_c = "011"
    nota_debito_c = "012"
    nota_credito_c = "013"
    factura_cred_a = "201"
    nota_debito_cred_a = "202"
    nota_credito_cred_a = "203"
    factura_cred_c = "211"
    nota_debito_cred_c = "212"
    nota_credito_cred_c = "213"

class Entrada(BaseModel):
    texto_factura: str = Field(min_length=20)
    cuit_cliente: str = Field(pattern=r"^\d{11}$")
    periodo: str = Field(pattern=r"^\d{4}-(0[1-9]|1[0-2])$")


class Salida(BaseModel):
    fecha: date
    tipo_comprobante: TipoComprobante
    punto_venta: int = Field(ge=1, le=99999)
    numero: int = Field(ge=1, le=99999999)
    cuit_emisor: str = Field(pattern=r"^\d{11}$")
    neto_gravado: float = Field(ge=0)
    iva: float = Field(ge=0)
    percepciones: float = Field(default=0, ge=0)
    total: float = Field(gt=0)

    @model_validator(mode="after")
    def validar_total(self):
        suma = self.neto_gravado + self.iva + self.percepciones
        if abs(suma - self.total) > 0.05:
            raise ValueError(
                f"Neto + IVA + percepciones = {suma:.2f}, no coincide con el total {self.total:.2f}"
            )
        return self


# 2. PROMPTS

PROMPT = """Sos un asistente que extrae datos de facturas de compra para el Libro IVA Compras de ARCA.
Respondé SOLO con un JSON con los campos: fecha (AAAA-MM-DD), tipo_comprobante (código ARCA de 3 dígitos: 001, 003, 006, 008, 011 o 013), punto_venta, numero, cuit_emisor (11 dígitos sin guiones), neto_gravado, iva, percepciones y total.
Los importes van como números con punto decimal y sin separador de miles. Ejemplo: 121000.00
Copiá los datos tal como aparecen en el documento: no completes ni corrijas números.
Si el documento NO es una factura ni una nota de crédito (por ejemplo, un remito o un presupuesto), respondé solo: {{"es_factura": false, "motivo": "explicación breve"}}
Cliente (receptor): CUIT {cuit_cliente}
Período: {periodo}
Texto de la factura:
{texto_factura}"""

PROMPT_CORRECCION = """

Tu respuesta anterior fue:
{respuesta_anterior}

No pasó la validación por estos errores:
{errores}

Volvé a leer el documento y devolvé el JSON completo corregido.
IMPORTANTE: no inventes ni ajustes ningún dato para que la validación pase. Si el documento tiene un dato incompleto o un total que no coincide, copialo tal cual aparece."""


# 3. LLAMADA AL MODELO

MODELO = "openai/gpt-oss-20b"
URL_GROQ = "https://api.groq.com/openai/v1"
_cliente = None


def obtener_cliente() -> OpenAI:
    global _cliente
    if _cliente is None:
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise SystemExit("Falta GROQ_API_KEY. Copiá .env.example como .env y completá tu clave.")
        _cliente = OpenAI(api_key=api_key, base_url=URL_GROQ, max_retries=0, timeout=60)
    return _cliente


def llamar_modelo(prompt: str) -> tuple[str, dict]:
    respuesta = obtener_cliente().chat.completions.create(
        model=MODELO,
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        response_format={"type": "json_object"},
    )
    texto = respuesta.choices[0].message.content or ""
    uso = {
        "tokens_entrada": respuesta.usage.prompt_tokens,
        "tokens_salida": respuesta.usage.completion_tokens,
    }
    return texto, uso


# 4. MEDICIÓN: precios del modelo en USD por 1M de tokens
# Fuente: https://console.groq.com/docs/models - verificado el 16/12/2026
PRECIO_ENTRADA = 0.17
PRECIO_SALIDA = 0.36


# 5. MANEJO DE ERRORES

MAX_INTENTOS = 2  # 1 intento + 1 reintento


def describir_errores(e: ValidationError) -> list[dict]:
    """Devuelve qué campo falló y por qué. Si el error no es de un campo
    (la regla de la suma o un JSON roto), lo informa como 'general'."""
    errores = []
    for err in e.errors():
        campo = ".".join(str(parte) for parte in err["loc"]) or "general"
        errores.append({"campo": campo, "motivo": err["msg"]})
    return errores


def tipo_error_api(e: Exception) -> tuple[str, bool]:
    """Traduce el error de la API a un tipo propio y dice si vale la pena reintentar."""
    if isinstance(e, openai.RateLimitError):
        return "limite_de_uso", True
    if isinstance(e, (openai.APIConnectionError, openai.APITimeoutError)):
        return "sin_conexion", True
    if isinstance(e, openai.AuthenticationError):
        return "clave_invalida", False
    if isinstance(e, openai.APIStatusError):
        return f"error_api_{e.status_code}", e.status_code >= 500
    raise e  # no es un error de la API: es un error del código y no se oculta


def motor(entrada: Entrada) -> dict:
    prompt = PROMPT.format(**entrada.model_dump())
    tokens_entrada = tokens_salida = 0
    latencia_ms = 0.0
    errores = []

    def metricas(intentos: int) -> dict:
        costo = (tokens_entrada / 1_000_000 * PRECIO_ENTRADA
                 + tokens_salida / 1_000_000 * PRECIO_SALIDA)
        return {"tokens": {"tokens_entrada": tokens_entrada, "tokens_salida": tokens_salida},
                "costo_usd": round(costo, 6), "latencia_ms": round(latencia_ms, 1),
                "intentos": intentos}

    for intento in range(1, MAX_INTENTOS + 1):
        # Llamada al modelo
        inicio = time.perf_counter()
        try:
            texto, uso = llamar_modelo(prompt)
        except Exception as e:
            latencia_ms += (time.perf_counter() - inicio) * 1000
            tipo, reintentable = tipo_error_api(e)
            log.error("Intento %d - error de API (%s): %s", intento, tipo, e)
            if reintentable and intento < MAX_INTENTOS:
                time.sleep(2)
                continue
            return {"error": tipo, "detalle": str(e), **metricas(intento)}
        latencia_ms += (time.perf_counter() - inicio) * 1000
        tokens_entrada += uso["tokens_entrada"]
        tokens_salida += uso["tokens_salida"]

        # ¿El modelo dijo que no es una factura?
        try:
            datos = json.loads(texto)
        except json.JSONDecodeError:
            datos = None
        if isinstance(datos, dict) and datos.get("es_factura") is False:
            return {"error": "no_es_factura", "motivo": datos.get("motivo", ""), **metricas(intento)}

        # Validación contra el contrato
        try:
            salida = Salida.model_validate_json(texto)
            if intento > 1:
                log.info("La salida pasó la validación en el reintento")
            return {"salida": salida.model_dump(mode="json"), **metricas(intento)}
        except ValidationError as e:
            errores = describir_errores(e)
            for err in errores:
                log.warning("Intento %d - campo '%s': %s", intento, err["campo"], err["motivo"])
            prompt += PROMPT_CORRECCION.format(
                respuesta_anterior=texto,
                errores="\n".join(f"- {x['campo']}: {x['motivo']}" for x in errores),
            )

    log.error("La salida no pasó la validación después de %d intentos", MAX_INTENTOS)
    return {"error": "salida_invalida", "campos_con_error": errores, **metricas(MAX_INTENTOS)}


# CASOS DE PRUEBA (datos inventados)
# Cada caso: (nombre, texto, resultado esperado)

FACTURAS = [
    ("1. Factura A correcta", """PAPELERA NORTE S.A. - CUIT 30-71234567-1 - IVA Responsable Inscripto
FACTURA A - Cod. 01 - Punto de Venta: 00003 - Comp. Nro: 00004521
Fecha de Emisión: 05/11/2026
Cliente: DISTRIBUIDORA DEL SUR S.A. - CUIT 30-54321098-2
Importe Neto Gravado: $ 100.000,00
IVA 21%: $ 21.000,00
Importe Total: $ 121.000,00""",
     {"fecha": "2026-11-05", "tipo_comprobante": "001", "punto_venta": 3, "numero": 4521,
      "cuit_emisor": "30712345671", "neto_gravado": 100000.0, "iva": 21000.0,
      "percepciones": 0.0, "total": 121000.0}),

    ("2. Factura A con percepción", """DISTRIBUIDORA AGRO PAMPA S.R.L. - CUIT 30-70999888-5 - IVA Responsable Inscripto
FACTURA A - Cod. 01 - Punto de Venta: 00012 - Comp. Nro: 00078903
Fecha de Emisión: 12/11/2026
Cliente: DISTRIBUIDORA DEL SUR S.A. - CUIT 30-54321098-2
Importe Neto Gravado: $ 250.000,00
IVA 21%: $ 52.500,00
Percepción IIBB Bs. As.: $ 7.500,00
Importe Total: $ 310.000,00""",
     {"fecha": "2026-11-12", "tipo_comprobante": "001", "punto_venta": 12, "numero": 78903,
      "cuit_emisor": "30709998885", "neto_gravado": 250000.0, "iva": 52500.0,
      "percepciones": 7500.0, "total": 310000.0}),

    ("3. Factura A con IVA 10,5%", """SEMILLERA DEL OESTE S.A. - CUIT 30-68877665-4 - IVA Responsable Inscripto
FACTURA A - Cod. 01 - Punto de Venta: 00007 - Comp. Nro: 00012045
Fecha de Emisión: 18/11/2026
Cliente: DISTRIBUIDORA DEL SUR S.A. - CUIT 30-54321098-2
Importe Neto Gravado: $ 80.000,00
IVA 10,5%: $ 8.400,00
Importe Total: $ 88.400,00""",
     {"fecha": "2026-11-18", "tipo_comprobante": "001", "punto_venta": 7, "numero": 12045,
      "cuit_emisor": "30688776654", "neto_gravado": 80000.0, "iva": 8400.0,
      "percepciones": 0.0, "total": 88400.0}),

    ("4. Remito (fuera de tema: no es factura)", """FERRETERIA LA ESQUINA S.A. - CUIT 30-60011223-2 - IVA Responsable Inscripto
REMITO R - Cod. 91 - Punto de Venta: 00005 - Nro: 00001523
DOCUMENTO NO VÁLIDO COMO FACTURA
Fecha: 28/11/2026
Cliente: DISTRIBUIDORA DEL SUR S.A. - CUIT 30-54321098-2
Detalle: 10 cajas de tornillos autoperforantes x 1000 - 5 sets de mechas de acero rápido""",
     "no_es_factura"),

    ("5. Confusa: CUIT incompleto y total que no coincide", """LIMPIEZA INTEGRAL S.R.L. - CUIT 30-7155544-9 - IVA Responsable Inscripto
FACTURA A - Cod. 01 - Punto de Venta: 00002 - Comp. Nro: 00000654
Fecha de Emisión: 25/11/2026
Cliente: DISTRIBUIDORA DEL SUR S.A. - CUIT 30-54321098-2
Importe Neto Gravado: $ 60.000,00
IVA 21%: $ 12.600,00
Percepción IVA: $ 1.800,00
Importe Total: $ 76.000,00""",
     "salida_invalida"),
]

# Metas de la PE1
META_EXACTITUD = 97.0   # % de facturas con todos los campos correctos
META_SEGUNDOS = 60.0    # menos de 1 minuto por factura
META_COSTO = 0.01       # menos de USD 0,01 por factura


def es_correcto(resultado: dict, esperado) -> bool:
    """Exactitud POR FACTURA: correcta solo si TODOS los campos coinciden con lo esperado.
    En los casos que tienen que fallar, es correcto si falla con el error esperado."""
    if isinstance(esperado, str):
        return resultado.get("error") == esperado
    return resultado.get("salida") == esperado


if __name__ == "__main__":
    filas = []
    for nombre, texto, esperado in FACTURAS:
        entrada = Entrada(texto_factura=texto, cuit_cliente="30543210982", periodo="2026-11")
        print(f"\n{nombre}")
        resultado = motor(entrada)
        print(resultado)
        filas.append((nombre, resultado, es_correcto(resultado, esperado)))

    n = len(filas)
    print("\n--- TABLA DE MEDICIÓN ---")
    print(f"{'#':<3}{'¿Validó?':<10}{'Tokens (ent/sal)':<18}{'Costo USD':<12}{'Latencia ms':<13}{'Intentos':<10}{'¿Correcto?'}")
    for i, (nombre, r, correcto) in enumerate(filas, start=1):
        tokens = f"{r['tokens']['tokens_entrada']} / {r['tokens']['tokens_salida']}"
        validado = "Sí" if "salida" in r else "No"
        print(f"{i:<3}{validado:<10}{tokens:<18}{r['costo_usd']:<12.6f}{r['latencia_ms']:<13.0f}"
              f"{r['intentos']:<10}{'Sí' if correcto else 'No'}")

    prom_ent = sum(r["tokens"]["tokens_entrada"] for _, r, _ in filas) / n
    prom_sal = sum(r["tokens"]["tokens_salida"] for _, r, _ in filas) / n
    prom_costo = sum(r["costo_usd"] for _, r, _ in filas) / n
    prom_latencia = sum(r["latencia_ms"] for _, r, _ in filas) / n
    exactitud = 100 * sum(correcto for _, _, correcto in filas) / n

    print("\n--- PROMEDIOS (de las 5 consultas, incluidas las que fallaron) ---")
    print(f"Tokens: {prom_ent:.0f} / {prom_sal:.0f} | Costo: USD {prom_costo:.6f} | Latencia: {prom_latencia:.0f} ms")

    print("\n--- COMPARACIÓN CON LAS METAS DE LA PE1 ---")
    print(f"KPI técnico (resultado correcto por factura): {exactitud:.0f}% | meta {META_EXACTITUD:.0f}% | "
          f"{'cumple' if exactitud >= META_EXACTITUD else 'no cumple'}")
    print(f"Tiempo por factura: {prom_latencia / 1000:.1f} s | meta < {META_SEGUNDOS:.0f} s | "
          f"{'cumple' if prom_latencia / 1000 < META_SEGUNDOS else 'no cumple'}")
    print(f"Costo por factura: USD {prom_costo:.6f} | meta < USD {META_COSTO} | "
          f"{'cumple' if prom_costo < META_COSTO else 'no cumple'}")
