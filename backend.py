"""Funciones de IA, documentos y audio para el simulador de entrevistas.

Toda la comunicación con DeepSeek se concentra en este archivo. La interfaz
(app.py) no conoce detalles del proveedor ni del formato de las respuestas.
"""

from __future__ import annotations

import io
import json
import os
import re
from typing import Any

import pypdf
import speech_recognition as sr
from dotenv import load_dotenv
from openai import OpenAI

# Se indica la ruta del .env para que funcione aunque Streamlit se abra desde
# otra carpeta. load_dotenv no sobrescribe una variable de entorno ya definida.
_RUTA_ENV = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
load_dotenv(_RUTA_ENV)

MODELO = "deepseek-chat"
URL_BASE = "https://api.deepseek.com"
LIMITE_CONTEXTO = 6000

DEEPSEEK_API_KEY = (os.getenv("DEEPSEEK_API_KEY") or "").strip()

# El cliente se crea una sola vez. Si todavía no existe una clave válida, la app
# puede arrancar y mostrar un aviso en lugar de fallar al importar este módulo.
if DEEPSEEK_API_KEY and DEEPSEEK_API_KEY != "sk-tu-clave-aqui":
    cliente = OpenAI(api_key=DEEPSEEK_API_KEY, base_url=URL_BASE)
else:
    cliente = None

_MENSAJE_CLAVE_FALTANTE = (
    "Falta configurar DEEPSEEK_API_KEY. Abre el archivo .env, pega tu clave "
    "de DeepSeek y reinicia la aplicación."
)


class ErrorConfiguracionAPI(RuntimeError):
    """Se lanza cuando no hay una clave de API disponible."""


def api_configurada() -> bool:
    """Indica si la aplicación tiene una clave de DeepSeek configurada."""
    return cliente is not None


def _obtener_cliente() -> OpenAI:
    if cliente is None:
        raise ErrorConfiguracionAPI(_MENSAJE_CLAVE_FALTANTE)
    return cliente


def extraer_texto_documento(archivo_subido: Any) -> str:
    """Extrae el texto de un PDF o TXT subido y lo limita a 6000 caracteres.

    ``archivo_subido`` es el objeto que devuelve ``st.file_uploader`` (debe
    ofrecer el método ``getvalue`` y un atributo ``name``).
    """
    if archivo_subido is None:
        return ""

    nombre = str(getattr(archivo_subido, "name", "") or "")
    extension = os.path.splitext(nombre)[1].lower()

    try:
        contenido = archivo_subido.getvalue()
    except AttributeError as exc:
        raise ValueError("El archivo recibido no se pudo leer correctamente.") from exc

    if not contenido:
        raise ValueError("El archivo está vacío.")

    if extension == ".pdf":
        try:
            lector = pypdf.PdfReader(io.BytesIO(contenido))
            if lector.is_encrypted:
                # Algunos PDF permiten abrirse con contraseña vacía.
                if not lector.decrypt(""):
                    raise ValueError("El PDF está protegido con contraseña.")
            paginas = [(pagina.extract_text() or "") for pagina in lector.pages]
            texto = "\n".join(paginas)
        except Exception as exc:
            if isinstance(exc, ValueError) and "contraseña" in str(exc):
                raise
            raise ValueError(
                "No se pudo leer el PDF. Verifica que el archivo no esté dañado."
            ) from exc
    elif extension == ".txt":
        try:
            texto = contenido.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError("El archivo .txt debe estar codificado en UTF-8.") from exc
    else:
        raise ValueError("Formato no compatible. Sube un archivo PDF o TXT.")

    texto = texto.replace("\x00", "")
    texto = re.sub(r"[ \t]+", " ", texto)
    texto = re.sub(r"\n{3,}", "\n\n", texto).strip()
    return texto[:LIMITE_CONTEXTO].strip()


def transcribir_audio(audio_bytes: bytes) -> str:
    """Transcribe un WAV en memoria con el reconocimiento de voz de Google.

    Se usa ``io.BytesIO`` para no necesitar PyAudio ni archivos temporales. Si
    el reconocimiento falla, se devuelve un mensaje en español que la interfaz
    puede mostrar al usuario.
    """
    if not audio_bytes:
        return "No se pudo procesar el audio porque está vacío. Graba de nuevo o escribe tu respuesta."

    try:
        reconocedor = sr.Recognizer()
        with sr.AudioFile(io.BytesIO(audio_bytes)) as fuente:
            audio = reconocedor.record(fuente)

        texto = reconocedor.recognize_google(audio, language="es-MX").strip()
        if not texto:
            return "No se pudo reconocer voz en el audio. Intenta hablar más claro o escribe tu respuesta."
        return texto
    except sr.UnknownValueError:
        return (
            "No se pudo reconocer voz en el audio. Intenta hablar más claro, "
            "acércate al micrófono o escribe tu respuesta."
        )
    except sr.RequestError:
        return (
            "No se pudo conectar con el servicio de transcripción. Revisa tu "
            "conexión a internet o escribe tu respuesta."
        )
    except Exception:
        return (
            "No se pudo transcribir el audio. Intenta grabar nuevamente o "
            "escribe tu respuesta."
        )


def _texto_preguntas_previas(historial: list[dict[str, Any]]) -> str:
    preguntas: list[str] = []
    for entrada in historial or []:
        if isinstance(entrada, dict):
            pregunta = str(entrada.get("pregunta", "")).strip()
        else:
            pregunta = str(entrada).strip()
        if pregunta:
            preguntas.append(pregunta)

    if not preguntas:
        return "(Todavía no se han hecho preguntas.)"
    return "\n".join(f"- {pregunta}" for pregunta in preguntas)


def generar_pregunta(
    rol: str,
    nivel: str,
    contexto: str,
    historial: list[dict[str, Any]],
) -> str:
    """Genera una pregunta técnica que no repita las anteriores."""
    rol = (rol or "").strip()
    nivel = (nivel or "").strip()
    if not rol:
        raise ValueError("Debes indicar un rol para la entrevista.")

    contexto = (contexto or "").strip()[:LIMITE_CONTEXTO]
    preguntas_previas = _texto_preguntas_previas(historial)

    mensaje_sistema = (
        "Eres un entrevistador técnico experto y justo. Hablas siempre en "
        "español y formulas una sola pregunta por turno. La pregunta debe ser "
        "clara, concreta, adecuada para el rol y el nivel indicados, y no debe "
        "repetir ninguna de las preguntas anteriores. No des la respuesta, no "
        "incluyas introducción ni comentarios: responde únicamente con la "
        "pregunta."
    )
    mensaje_usuario = f"""
Rol de la vacante: {rol}
Nivel del candidato: {nivel}

Contexto opcional (CV o temario del candidato):
<<<
{contexto or "Sin contexto adicional."}
>>>

Preguntas ya realizadas en esta entrevista:
{preguntas_previas}

Genera la siguiente pregunta técnica para continuar la entrevista.
""".strip()

    try:
        respuesta = _obtener_cliente().chat.completions.create(
            model=MODELO,
            messages=[
                {"role": "system", "content": mensaje_sistema},
                {"role": "user", "content": mensaje_usuario},
            ],
            temperature=0.7,
            max_tokens=350,
        )
        contenido = (respuesta.choices[0].message.content or "").strip()
    except ErrorConfiguracionAPI:
        raise
    except Exception as exc:
        raise RuntimeError(
            "No se pudo generar la pregunta. Verifica tu conexión a internet "
            f"y que DEEPSEEK_API_KEY sea válida. Detalle: {exc}"
        ) from exc

    if not contenido:
        raise RuntimeError(
            "DeepSeek devolvió una respuesta vacía. Intenta iniciar la entrevista de nuevo."
        )

    return contenido.strip().strip('"')


def _evaluacion_por_defecto() -> dict[str, Any]:
    return {
        "puntaje": 0,
        "fortalezas": [
            "Tu respuesta quedó registrada en el historial de la entrevista.",
            "Puedes continuar practicando con la siguiente pregunta.",
        ],
        "mejoras": [
            "Verifica tu conexión a internet y que DEEPSEEK_API_KEY sea válida.",
            "Vuelve a enviar tu respuesta para obtener una evaluación automática.",
        ],
        "feedback_corto": (
            "No se pudo generar la evaluación automática en este momento. "
            "Revisa la conexión o la clave de la API."
        ),
    }


def _extraer_json(contenido: str) -> dict[str, Any]:
    """Extrae el objeto JSON aunque el modelo añada texto o un bloque Markdown."""
    limpio = (contenido or "").strip()
    if not limpio:
        raise ValueError("La respuesta del modelo está vacía.")

    limpio = re.sub(r"^```(?:json)?\s*", "", limpio, flags=re.IGNORECASE)
    limpio = re.sub(r"\s*```$", "", limpio)

    inicio = limpio.find("{")
    fin = limpio.rfind("}")
    if inicio == -1 or fin < inicio:
        raise ValueError("La respuesta no contiene un objeto JSON.")

    datos = json.loads(limpio[inicio : fin + 1])
    if not isinstance(datos, dict):
        raise ValueError("El JSON recibido no es un objeto.")
    return datos


def _normalizar_puntaje(valor: Any) -> int:
    numero: float | None = None
    if isinstance(valor, (int, float)) and not isinstance(valor, bool):
        numero = float(valor)
    elif isinstance(valor, str):
        coincidencia = re.search(r"-?\d+(?:[.,]\d+)?", valor)
        if coincidencia:
            numero = float(coincidencia.group(0).replace(",", "."))

    if numero is None:
        return 0
    return max(0, min(100, int(round(numero))))


def _normalizar_lista(valor: Any, por_defecto: list[str]) -> list[str]:
    if isinstance(valor, str):
        candidatos = [valor]
    elif isinstance(valor, (list, tuple)):
        candidatos = list(valor)
    else:
        candidatos = []

    limpios: list[str] = []
    for candidato in candidatos:
        if isinstance(candidato, (dict, list, tuple)):
            continue
        texto = str(candidato).strip()
        if texto and texto not in limpios:
            limpios.append(texto)

    limpios = limpios[:2]
    relleno = [texto for texto in por_defecto if texto not in limpios]
    while len(limpios) < 2 and relleno:
        limpios.append(relleno.pop(0))
    while len(limpios) < 2:
        limpios.append("Sin detalle adicional.")
    return limpios


def _normalizar_evaluacion(datos: dict[str, Any]) -> dict[str, Any]:
    por_defecto = _evaluacion_por_defecto()

    feedback = datos.get("feedback_corto")
    if not isinstance(feedback, str) or not feedback.strip():
        feedback = por_defecto["feedback_corto"]

    return {
        "puntaje": _normalizar_puntaje(datos.get("puntaje")),
        "fortalezas": _normalizar_lista(
            datos.get("fortalezas"), por_defecto["fortalezas"]
        ),
        "mejoras": _normalizar_lista(datos.get("mejoras"), por_defecto["mejoras"]),
        "feedback_corto": feedback.strip(),
    }


def evaluar_respuesta(rol: str, pregunta: str, respuesta_usuario: str) -> dict[str, Any]:
    """Evalúa una respuesta y devuelve siempre el diccionario esperado.

    Si hay un problema de red, de la API o del parseo del JSON, se devuelven
    valores por defecto para que la interfaz pueda continuar sin romperse.
    """
    try:
        respuesta_usuario = (respuesta_usuario or "").strip()
        if not respuesta_usuario:
            return _evaluacion_por_defecto()

        mensaje_sistema = """
Eres un evaluador experto de entrevistas técnicas. Evalúa la respuesta del
candidato de forma justa, concreta y constructiva, en español. El formato de
salida solicitado es json. Debes responder únicamente con un objeto JSON
válido, sin Markdown ni texto adicional, usando exactamente esta estructura:
{
  "puntaje": 0,
  "fortalezas": ["fortaleza 1", "fortaleza 2"],
  "mejoras": ["mejora 1", "mejora 2"],
  "feedback_corto": "conclusión breve"
}
El campo "puntaje" debe ser un entero entre 0 y 100. Los campos "fortalezas" y
"mejoras" deben ser listas de exactamente dos textos breves. El campo
"feedback_corto" debe ser una sola frase. El JSON debe ser válido.
""".strip()

        mensaje_usuario = f"""
Rol evaluado: {rol}
Pregunta realizada: {pregunta}

Respuesta del candidato:
<<<
{respuesta_usuario}
>>>

Evalúa la respuesta según la precisión técnica, la claridad y la profundidad
esperadas para el rol. Devuelve el resultado con el JSON solicitado.
""".strip()

        respuesta = _obtener_cliente().chat.completions.create(
            model=MODELO,
            messages=[
                {"role": "system", "content": mensaje_sistema},
                {"role": "user", "content": mensaje_usuario},
            ],
            temperature=0.2,
            response_format={"type": "json_object"},
            max_tokens=500,
        )
        contenido = respuesta.choices[0].message.content or ""
        return _normalizar_evaluacion(_extraer_json(contenido))
    except Exception:
        return _evaluacion_por_defecto()
