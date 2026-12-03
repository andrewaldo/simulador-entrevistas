"""Interfaz Streamlit del simulador de entrevistas técnicas con IA."""

from __future__ import annotations

import hashlib
from typing import Any

import streamlit as st

import backend

st.set_page_config(
    page_title="Simulador de Entrevistas IA",
    page_icon="🎤",
    layout="centered",
)

ROLES = [
    "Desarrollador Python",
    "Analista de Datos",
    "Desarrollo Web",
    "Bases de Datos SQL",
    "Otro (personalizado)",
]
NIVELES = ["Junior", "Mid", "Senior"]


def _inicializar_estado() -> None:
    valores_iniciales = {
        "entrevista_activa": False,
        "entrevista_finalizada": False,
        "pregunta_actual": "",
        "num_pregunta": 0,
        "total_preguntas": 3,
        "historial": [],
        "texto_respuesta": "",
        "respuesta_actual": "",
        "evaluacion_actual": None,
        "audio_hash": None,
        "sesion_id": 0,
        "rol_entrevista": "",
        "nivel_entrevista": "",
        "contexto_entrevista": "",
        "error_entrevista": "",
    }
    for clave, valor in valores_iniciales.items():
        if clave not in st.session_state:
            st.session_state[clave] = valor


def _reiniciar_sesion() -> None:
    """Limpia una entrevista anterior antes de crear una nueva."""
    sesion = st.session_state
    sesion.sesion_id = int(sesion.sesion_id) + 1
    sesion.entrevista_activa = False
    sesion.entrevista_finalizada = False
    sesion.pregunta_actual = ""
    sesion.num_pregunta = 0
    sesion.total_preguntas = 3
    sesion.historial = []
    sesion.texto_respuesta = ""
    sesion.respuesta_actual = ""
    sesion.evaluacion_actual = None
    sesion.audio_hash = None
    sesion.rol_entrevista = ""
    sesion.nivel_entrevista = ""
    sesion.contexto_entrevista = ""
    sesion.error_entrevista = ""


def _preparar_entrevista(
    rol: str, nivel: str, total_preguntas: int, contexto: str, pregunta: str
) -> None:
    sesion = st.session_state
    sesion.entrevista_activa = True
    sesion.entrevista_finalizada = False
    sesion.pregunta_actual = pregunta
    sesion.num_pregunta = 1
    sesion.total_preguntas = int(total_preguntas)
    sesion.historial = []
    sesion.texto_respuesta = ""
    sesion.respuesta_actual = ""
    sesion.evaluacion_actual = None
    sesion.audio_hash = None
    sesion.rol_entrevista = rol
    sesion.nivel_entrevista = nivel
    sesion.contexto_entrevista = contexto
    sesion.error_entrevista = ""


def _clave_audio() -> str:
    return f"audio_{st.session_state.sesion_id}_{st.session_state.num_pregunta}"


def _configurar_barra_lateral() -> None:
    with st.sidebar:
        st.header("Configuración")
        st.caption("Define la entrevista y pulsa el botón para comenzar.")

        opcion_rol = st.selectbox(
            "Rol de la vacante",
            ROLES,
            key="selector_rol",
        )

        if opcion_rol == "Otro (personalizado)":
            rol = st.text_input(
                "Escribe el rol",
                key="rol_personalizado",
                placeholder="Ej. Ingeniero de Machine Learning",
            ).strip()
        else:
            rol = opcion_rol

        nivel = st.selectbox("Nivel de dificultad", NIVELES, key="selector_nivel")
        total_preguntas = st.slider(
            "Cantidad de preguntas",
            min_value=3,
            max_value=5,
            value=3,
            step=1,
            key="selector_cantidad",
        )

        archivo = st.file_uploader(
            "CV o temario (opcional)",
            type=["pdf", "txt"],
            key="selector_archivo",
            help=(
                "La IA usará este documento como contexto para adaptar las "
                "preguntas a tu experiencia o al temario del curso."
            ),
        )

        if not backend.api_configurada():
            st.warning(
                "Falta configurar tu clave de DeepSeek en el archivo .env. "
                "Después de editarlo, reinicia la aplicación."
            )

        st.divider()
        iniciar = st.button(
            "Iniciar / Reiniciar Entrevista",
            type="primary",
            use_container_width=True,
            key="btn_iniciar",
        )
        st.caption("Motor: DeepSeek · modelo deepseek-chat")

        if not iniciar:
            return

        if not rol:
            st.error("Escribe un rol para poder iniciar la entrevista.")
            return

        contexto = ""
        if archivo is not None:
            try:
                with st.spinner("Leyendo el documento..."):
                    contexto = backend.extraer_texto_documento(archivo)
            except ValueError as exc:
                st.warning(f"No se pudo usar el documento: {exc}")
            else:
                if not contexto:
                    st.warning(
                        "El documento no contiene texto legible. La entrevista "
                        "continuará sin ese contexto."
                    )

        if not backend.api_configurada():
            st.error(
                "Configura DEEPSEEK_API_KEY en el archivo .env y reinicia la "
                "aplicación antes de iniciar una entrevista."
            )
            return

        _reiniciar_sesion()

        with st.spinner("Generando la primera pregunta..."):
            try:
                pregunta = backend.generar_pregunta(rol, nivel, contexto, [])
            except Exception as exc:
                st.session_state.error_entrevista = str(exc)
                return

        _preparar_entrevista(rol, nivel, total_preguntas, contexto, pregunta)


def _mostrar_bienvenida() -> None:
    if st.session_state.error_entrevista:
        st.error(st.session_state.error_entrevista)

    st.subheader("Prepárate para tu próxima entrevista técnica")
    st.write(
        "Este simulador te hace preguntas adaptadas a tu rol y nivel, evalúa "
        "cada respuesta y te muestra fortalezas y áreas de mejora."
    )

    columna_voz, columna_texto = st.columns(2)
    with columna_voz:
        st.markdown("### 🎙️ Habla")
        st.write(
            "Graba tu respuesta con el micrófono. El audio se transcribe "
            "automáticamente al español."
        )
    with columna_texto:
        st.markdown("### ✍️ Escribe")
        st.write(
            "También puedes corregir la transcripción o redactar toda tu "
            "respuesta directamente en el cuadro de texto."
        )

    st.info(
        "Configura el rol, el nivel y la cantidad de preguntas en el panel "
        "lateral. Luego pulsa **Iniciar / Reiniciar Entrevista**."
    )

    if not backend.api_configurada():
        st.error(
            "La aplicación necesita una clave de DeepSeek. Abre el archivo "
            ".env, agrega `DEEPSEEK_API_KEY=tu-clave` y reinicia la app."
        )


def _procesar_audio(audio: Any) -> None:
    try:
        audio_bytes = audio.getvalue()
    except AttributeError:
        audio_bytes = bytes(audio)

    if not audio_bytes:
        return

    huella = hashlib.sha256(audio_bytes).hexdigest()
    if huella == st.session_state.audio_hash:
        return

    # Se marca antes de transcribir para no repetir la llamada en cada rerun.
    st.session_state.audio_hash = huella

    with st.spinner("Transcribiendo tu respuesta..."):
        transcripcion = backend.transcribir_audio(audio_bytes)

    if transcripcion.startswith("No se pudo"):
        st.warning(transcripcion)
    else:
        st.session_state.texto_respuesta = transcripcion.strip()
        st.success("Transcripción lista. Revísala antes de enviarla.")


def _mostrar_formulario_respuesta() -> None:
    st.markdown("#### Tu respuesta")
    st.caption(
        "Graba un audio o escribe directamente. Siempre puedes editar la "
        "transcripción antes de enviarla."
    )

    # sample_rate se añadió en Streamlit 1.50. Se mantiene el respaldo para
    # que la aplicación también funcione con la versión mínima 1.40.
    opciones_audio = {
        "key": _clave_audio(),
        "help": (
            "El audio se envía al servicio de reconocimiento de voz de Google "
            "para obtener la transcripción."
        ),
    }
    try:
        audio = st.audio_input(
            "Graba tu respuesta por voz",
            sample_rate=16000,
            **opciones_audio,
        )
    except TypeError:
        audio = st.audio_input("Graba tu respuesta por voz", **opciones_audio)

    if audio is not None:
        _procesar_audio(audio)

    respuesta = st.text_area(
        "Revisa o edita tu respuesta",
        key="texto_respuesta",
        height=170,
        placeholder="Escribe aquí tu respuesta técnica...",
        help="Si el micrófono no reconoce bien alguna palabra, corrígela aquí.",
    )

    enviar = st.button(
        "Enviar Respuesta",
        type="primary",
        use_container_width=True,
        key=f"btn_enviar_{st.session_state.sesion_id}_{st.session_state.num_pregunta}",
    )
    if not enviar:
        return

    respuesta = respuesta.strip()
    if not respuesta:
        st.warning("Escribe o graba una respuesta antes de enviarla.")
        return

    with st.spinner("Evaluando tu respuesta..."):
        evaluacion = backend.evaluar_respuesta(
            st.session_state.rol_entrevista,
            st.session_state.pregunta_actual,
            respuesta,
        )

    st.session_state.historial.append(
        {
            "numero": st.session_state.num_pregunta,
            "pregunta": st.session_state.pregunta_actual,
            "respuesta": respuesta,
            "evaluacion": evaluacion,
        }
    )
    st.session_state.respuesta_actual = respuesta
    st.session_state.evaluacion_actual = evaluacion
    st.rerun()


def _ir_a_siguiente_pregunta() -> None:
    sesion = st.session_state
    numero = int(sesion.num_pregunta)
    total = int(sesion.total_preguntas)

    if numero >= total:
        sesion.entrevista_finalizada = True
        st.rerun()

    with st.spinner("Generando la siguiente pregunta..."):
        try:
            nueva_pregunta = backend.generar_pregunta(
                sesion.rol_entrevista,
                sesion.nivel_entrevista,
                sesion.contexto_entrevista,
                sesion.historial,
            )
        except Exception as exc:
            st.error(
                "No se pudo generar la siguiente pregunta. Inténtalo de nuevo. "
                f"Detalle: {exc}"
            )
            return

    sesion.num_pregunta = numero + 1
    sesion.pregunta_actual = nueva_pregunta
    sesion.texto_respuesta = ""
    sesion.respuesta_actual = ""
    sesion.evaluacion_actual = None
    sesion.audio_hash = None
    st.rerun()


def _mostrar_evaluacion() -> None:
    sesion = st.session_state
    evaluacion = sesion.evaluacion_actual or {}
    puntaje = int(evaluacion.get("puntaje", 0) or 0)
    fortalezas = list(evaluacion.get("fortalezas", [])) or ["Sin detalle disponible."]
    mejoras = list(evaluacion.get("mejoras", [])) or ["Sin detalle disponible."]
    feedback = str(evaluacion.get("feedback_corto", "")).strip()

    st.divider()
    st.subheader("Evaluación de tu respuesta")

    columna_puntaje, columna_barra = st.columns([1, 2])
    with columna_puntaje:
        st.metric("Puntaje", f"{puntaje}/100")
    with columna_barra:
        st.progress(
            max(0.0, min(1.0, puntaje / 100)),
            text=f"Desempeño en esta respuesta: {puntaje}%",
        )

    if feedback:
        st.write(f"**Retroalimentación:** {feedback}")

    columna_fortalezas, columna_mejoras = st.columns(2)
    with columna_fortalezas:
        st.markdown("##### ✅ Fortalezas")
        for fortaleza in fortalezas:
            st.markdown(f"- {fortaleza}")
    with columna_mejoras:
        st.markdown("##### 🎯 Áreas de mejora")
        for mejora in mejoras:
            st.markdown(f"- {mejora}")

    with st.expander("Ver la respuesta que enviaste"):
        st.write(sesion.respuesta_actual)

    es_ultima = int(sesion.num_pregunta) >= int(sesion.total_preguntas)
    texto_boton = "Ver resultados finales" if es_ultima else "Siguiente Pregunta"

    if st.button(
        texto_boton,
        type="primary",
        use_container_width=True,
        key=f"btn_siguiente_{sesion.sesion_id}_{sesion.num_pregunta}",
    ):
        _ir_a_siguiente_pregunta()


def _mostrar_pregunta_actual() -> None:
    sesion = st.session_state
    numero = int(sesion.num_pregunta)
    total = int(sesion.total_preguntas)

    progreso = 0.0 if total <= 0 else min(max((numero - 1) / total, 0.0), 1.0)
    st.progress(progreso, text=f"Pregunta {numero} de {total}")
    st.caption(
        f"Rol: {sesion.rol_entrevista}  ·  Nivel: {sesion.nivel_entrevista}"
    )

    st.subheader(f"Pregunta {numero}")
    st.info(sesion.pregunta_actual)

    if sesion.evaluacion_actual is None:
        _mostrar_formulario_respuesta()
    else:
        _mostrar_evaluacion()


def _mostrar_resultados() -> None:
    sesion = st.session_state
    historial = sesion.historial or []
    puntajes = [
        int(entrada.get("evaluacion", {}).get("puntaje", 0) or 0)
        for entrada in historial
    ]
    promedio = sum(puntajes) / len(puntajes) if puntajes else 0.0

    st.success("¡Entrevista finalizada! Revisa tu desempeño a continuación.")
    st.header("Resultados de la entrevista")

    columna_1, columna_2, columna_3 = st.columns(3)
    with columna_1:
        st.metric("Puntaje promedio", f"{promedio:.1f}/100")
    with columna_2:
        st.metric(
            "Preguntas respondidas",
            f"{len(historial)}/{int(sesion.total_preguntas)}",
        )
    with columna_3:
        st.metric("Nivel", sesion.nivel_entrevista)

    st.progress(
        max(0.0, min(1.0, promedio / 100)),
        text=f"Puntaje global: {promedio:.1f} de 100",
    )

    st.subheader("Historial completo")
    for indice, entrada in enumerate(historial, start=1):
        evaluacion = entrada.get("evaluacion", {})
        puntaje = int(evaluacion.get("puntaje", 0) or 0)
        with st.expander(f"Pregunta {indice} · {puntaje}/100"):
            st.markdown("**Pregunta**")
            st.write(entrada.get("pregunta", ""))
            st.markdown("**Tu respuesta**")
            st.write(entrada.get("respuesta", ""))

            fortalezas = evaluacion.get("fortalezas", []) or []
            mejoras = evaluacion.get("mejoras", []) or []
            if fortalezas:
                st.markdown("**Fortalezas**")
                for fortaleza in fortalezas:
                    st.markdown(f"- {fortaleza}")
            if mejoras:
                st.markdown("**Áreas de mejora**")
                for mejora in mejoras:
                    st.markdown(f"- {mejora}")

            feedback = str(evaluacion.get("feedback_corto", "")).strip()
            if feedback:
                st.caption(feedback)

    st.info(
        "Para practicar otra entrevista, ajusta la configuración en el panel "
        "lateral y pulsa **Iniciar / Reiniciar Entrevista**."
    )


def main() -> None:
    _inicializar_estado()
    _configurar_barra_lateral()

    st.title("🎤 Simulador de Entrevistas Técnicas")
    st.caption(
        "Practica con voz e inteligencia artificial y mejora antes de tu próxima entrevista."
    )

    if st.session_state.entrevista_activa:
        if st.session_state.entrevista_finalizada:
            _mostrar_resultados()
        else:
            _mostrar_pregunta_actual()
    else:
        _mostrar_bienvenida()


if __name__ == "__main__":
    main()
