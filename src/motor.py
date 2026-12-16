import json
import os
import time
from datetime import date
from enum import Enum
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field, ValidationError, model_validator

load_dotenv()


# 1. CONTRATO DE DATOS

class TipoComprobante(str, Enum):
    factura_a = "001"
    nota_credito_a = "003"
    factura_b = "006"
    nota_credito_b = "008"
    factura_c = "011"
    nota_credito_c = "013"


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


# 2. PROMPT COMO PLANTILLA SEPARADA

PROMPT = """Sos un asistente que extrae datos de facturas de compra para el Libro IVA Compras de ARCA.
Respondé SOLO con un JSON con los campos: fecha (AAAA-MM-DD), tipo_comprobante (código ARCA de 3 dígitos: 001, 003, 006, 008, 011 o 013), punto_venta, numero, cuit_emisor (11 dígitos sin guiones), neto_gravado, iva, percepciones y total.
Los importes van como números con punto decimal y sin separador de miles. Ejemplo: 121000.00
Cliente (receptor): CUIT {cuit_cliente}
Período: {periodo}
Texto de la factura:
{texto_factura}"""


# 3. LLAMADA AL MODELO (real): librería de OpenAI apuntando a la API de Groq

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


# 4. MEDICIÓN: precios del modelo en USD por 1M de tokens (se completan en el puntito 4)

PRECIO_ENTRADA = 0.0
PRECIO_SALIDA = 0.0


def motor(entrada: Entrada) -> dict:
    inicio = time.perf_counter()
    texto, uso = llamar_modelo(PROMPT.format(**entrada.model_dump()))
    latencia_ms = (time.perf_counter() - inicio) * 1000
    costo = (uso["tokens_entrada"] / 1_000_000 * PRECIO_ENTRADA
             + uso["tokens_salida"] / 1_000_000 * PRECIO_SALIDA)

    # 5. MANEJO DE ERRORES: en el puntito 5 sumamos el reintento y el error estructurado
    try:
        salida = Salida.model_validate_json(texto)
    except ValidationError as e:
        return {"error": [err["loc"] for err in e.errors()]}
    return {"salida": salida.model_dump(mode="json"), "tokens": uso,
            "costo_usd": costo, "latencia_ms": round(latencia_ms, 1)}


# EJEMPLO DE USO

FACTURA_EJEMPLO = """PAPELERA NORTE S.A. - CUIT 30-71234567-1 - IVA Responsable Inscripto
FACTURA A - Cod. 01 - Punto de Venta: 00003 - Comp. Nro: 00004521
Fecha de Emisión: 05/11/2026
Cliente: DISTRIBUIDORA DEL SUR S.A. - CUIT 30-54321098-2
Importe Neto Gravado: $ 100.000,00
IVA 21%: $ 21.000,00
Importe Total: $ 121.000,00"""

if __name__ == "__main__":
    entrada = Entrada(texto_factura=FACTURA_EJEMPLO, cuit_cliente="30543210982", periodo="2026-11")
    print(motor(entrada))