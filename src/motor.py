import json
import time
from enum import Enum
from pydantic import BaseModel, Field, ValidationError

# 1. CONTRATO DE DATOS: cambiá estos campos por los de tu historia de usuario
class Categoria(str, Enum):
    estado_pedido = "estado_pedido"
    cambio = "cambio"
    devolucion = "devolucion"
    otra = "otra"

class Entrada(BaseModel):
    consulta: str = Field(min_length=5)
    id_pedido: str = Field(pattern=r"^A-\d{4}$")

class Salida(BaseModel):
    categoria: Categoria
    respuesta_sugerida: str = Field(min_length=10)
    requiere_humano: bool
    confianza: float = Field(ge=0, le=1)

# 2. PROMPT COMO PLANTILLA SEPARADA
PROMPT = """Sos el asistente de atención al cliente de TiendaSur.
Respondé SOLO con un JSON con los campos: categoria, respuesta_sugerida, requiere_humano y confianza.
Consulta: {consulta}
Pedido: {id_pedido}"""

# 3. LLAMADA AL MODELO (simulada): reemplazala por OpenAI o Anthropic
def llamar_modelo(prompt: str) -> tuple[str, dict]:
    texto = json.dumps({
        "categoria": "devolucion",
        "respuesta_sugerida": "Podés devolverlo dentro de los 30 días de la compra.",
        "requiere_humano": False,
        "confianza": 0.9,
    })
    uso = {"tokens_entrada": 120, "tokens_salida": 40}  # en la API real salen del campo usage
    return texto, uso

# 4. MEDICIÓN: completá con los precios publicados de tu modelo (USD por 1M de tokens)
PRECIO_ENTRADA = 0.0
PRECIO_SALIDA = 0.0

def motor(entrada: Entrada) -> dict:
    inicio = time.perf_counter()
    texto, uso = llamar_modelo(PROMPT.format(**entrada.model_dump()))
    latencia_ms = (time.perf_counter() - inicio) * 1000
    costo = (uso["tokens_entrada"] / 1_000_000 * PRECIO_ENTRADA
             + uso["tokens_salida"] / 1_000_000 * PRECIO_SALIDA)
    # 5. MANEJO DE ERRORES: sumá acá el reintento y el error estructurado
    try:
        salida = Salida.model_validate_json(texto)
    except ValidationError as e:
        return {"error": [err["loc"] for err in e.errors()]}
    return {"salida": salida.model_dump(mode="json"), "tokens": uso,
            "costo_usd": costo, "latencia_ms": round(latencia_ms, 1)}

if __name__ == "__main__":
    print(motor(Entrada(consulta="Quiero devolver mi pedido", id_pedido="A-1043")))