import argparse
import os
from pathlib import Path

import requests


VLLM_BASE_URL = os.getenv("VLLM_BASE_URL")
VLLM_API_KEY = os.getenv("VLLM_API_KEY")
DIARIZATION_BASE_URL = os.getenv(
    "VLLM_DIARIZATION_BASE_URL",
    VLLM_BASE_URL or "http://localhost:8000/v1",
).rstrip("/")
EVALUATION_BASE_URL = os.getenv(
    "VLLM_EVALUATION_BASE_URL",
    VLLM_BASE_URL or "http://localhost:8001/v1",
).rstrip("/")
DIARIZATION_API_KEY = os.getenv("VLLM_DIARIZATION_API_KEY", VLLM_API_KEY)
EVALUATION_API_KEY = os.getenv("VLLM_EVALUATION_API_KEY", VLLM_API_KEY)
DIARIZATION_MODEL = os.getenv(
    "VLLM_DIARIZATION_MODEL", "google/gemma-3-12b-it"
)
EVALUATION_MODEL = os.getenv(
    "VLLM_EVALUATION_MODEL", "openai/gpt-oss-120b"
)

EVALUATION_CRITERIA = """
{
  "Comunicación": {
    "Puntos totales": 5,
    "Subpuntos": {
      "Se presenta al Paciente": {"PuntosPregunta": 5}
    }
  },
  "Identificación del Paciente (Datos de filiación)": {
    "Puntos totales": 5,
    "Subpuntos": {
      "Pregunta su nombre": {"PuntosPregunta": 2},
      "Edad": {"PuntosPregunta": 1},
      "Estado Civil": {"PuntosPregunta": 1},
      "Lugar de procedencia": {"PuntosPregunta": 1}
    }
  },
  "Motivo de la consulta": {
    "Puntos totales": 5,
    "Subpuntos": {
      "Por qué acude a la consulta": {"PuntosPregunta": 5}
    }
  },
  "Historia del proceso actual": {
    "Puntos totales": 5,
    "Subpuntos": {
      "Inicio del cuadro (Fecha, hora y modo brusco/progresivo)": {"PuntosPregunta": 1},
      "Lateralidad (Unilateral / Bilateral)": {"PuntosPregunta": 1},
      "Duración de los síntomas (horas, días)": {"PuntosPregunta": 1},
      "Evolución (Estable, empeoramiento o mejoría parcial)": {"PuntosPregunta": 1},
      "Episodios parecidos anteriormente": {"PuntosPregunta": 1}
    }
  },
  "Síntomas acompañantes": {
    "Puntos totales": 16,
    "Subpuntos": {
      "Otalgia y otorrea": {"PuntosPregunta": 1},
      "Dolor retroauricular": {"PuntosPregunta": 1},
      "Audición (Hipoacusia / Hiperacusia)": {"PuntosPregunta": 2},
      "Alteración del gusto (2/3 anteriores de la lengua)": {"PuntosPregunta": 2},
      "Disminución de la salivación": {"PuntosPregunta": 2},
      "Ojo seco o lagrimeo excesivo": {"PuntosPregunta": 2},
      "Erupción vesicular": {"PuntosPregunta": 2},
      "Alteración Salivación (Sialorrea / Sequedad bucal)": {"PuntosPregunta": 2},
      "Sensación de plenitud auricular": {"PuntosPregunta": 2}
    }
  },
  "Factores desencadenantes": {
    "Puntos totales": 7,
    "Subpuntos": {
      "Infección viral reciente (VHS, VZV, COVID)": {"PuntosPregunta": 2},
      "Exposición al frío o corrientes de aire": {"PuntosPregunta": 2},
      "Estrés intenso": {"PuntosPregunta": 1},
      "Cirugía reciente": {"PuntosPregunta": 1},
      "Traumatismo craneoencefálico": {"PuntosPregunta": 1}
    }
  },
  "Síntomas generales y neurológicos": {
    "Puntos totales": 5,
    "Subpuntos": {
      "Fiebre": {"PuntosPregunta": 1},
      "Malestar general": {"PuntosPregunta": 1},
      "Síntomas neurológicos": {"PuntosPregunta": 1},
      "Cefalea": {"PuntosPregunta": 1},
      "Vértigo": {"PuntosPregunta": 1}
    }
  },
  "Antecedentes personales y salud": {
    "Puntos totales": 11,
    "Subpuntos": {
      "Episodios previos de parálisis facial": {"PuntosPregunta": 2},
      "Síntomas respiratorios previos": {"PuntosPregunta": 2},
      "Enfermedades Previas (DM, HTA, Autoinmunes, VIH, Sarcoidosis, Embarazo)": {"PuntosPregunta": 2},
      "Alergias": {"PuntosPregunta": 1},
      "Intervenciones Quirúrgicas": {"PuntosPregunta": 2},
      "Toma de Medicamentos": {"PuntosPregunta": 2}
    }
  },
  "Medio Laboral": {
    "Puntos totales": 6,
    "Subpuntos": {
      "Profesión y Situación Laboral": {"PuntosPregunta": 1},
      "Exposición a Frío": {"PuntosPregunta": 2},
      "Exposición a Vibraciones": {"PuntosPregunta": 1},
      "Exposición a Tóxicos (Metales, Solventes, Plaguicidas)": {"PuntosPregunta": 2}
    }
  },
  "Hábitos y Antecedentes familiares": {
    "Puntos totales": 8,
    "Subpuntos": {
      "Hábitos (Tabaco, Alcohol, Drogas)": {"PuntosPregunta": 3},
      "Enfermedades Hereditarias (Diabetes, HTA)": {"PuntosPregunta": 2},
      "Parálisis facial recurrente en la familia": {"PuntosPregunta": 1},
      "Enfermedades neurológicas familiares": {"PuntosPregunta": 1},
      "Enfermedades hereditarias generales": {"PuntosPregunta": 1}
    }
  }
}
"""


def chat_with_vllm(messages, model, base_url, api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    response = requests.post(
        f"{base_url}/chat/completions",
        json={"model": model, "messages": messages},
        headers=headers,
        timeout=600,
    )
    response.raise_for_status()
    return response.json()["choices"][0]["message"]["content"]


def diarize_text(plain_text):
    print(f"Diarización con vLLM (modelo: {DIARIZATION_MODEL})...")
    prompt = f"""
    Te voy a mandar una conversación entre medico y paciente, y necesito que me digas quien de los dos es el que
    esta diciendo cada linea de la conversación. Como output, quiero que me devuelvas la propia conversación pero
    acotando al principio de cada linea si es el MEDICO: o el PACIENTE: el que la dice.
    Ahi te va la conversación:

    {plain_text}
    """
    return chat_with_vllm(
        [{"role": "user", "content": prompt}],
        DIARIZATION_MODEL,
        DIARIZATION_BASE_URL,
        DIARIZATION_API_KEY,
    )


def evaluate(texto_estructurado):
    print(f"Evaluación clínica con vLLM (modelo: {EVALUATION_MODEL})...")
    prompt = f"""Te voy a mandar unos criterios que sirven para evaluar como de correctamente sigue un medico su protocolo a la hora de consultar a un paciente. Junto con los criterios, te voy a mandar una conversacion entre un medico y un paciente.
    Basandote en los criterios, quiero que me evalues la puntuación que consigue el medico en esta conversación.
    Criterios:
    {EVALUATION_CRITERIA}
    Ahi te va la conversación:
    {texto_estructurado}
    """
    return chat_with_vllm(
        [{"role": "user", "content": prompt}],
        EVALUATION_MODEL,
        EVALUATION_BASE_URL,
        EVALUATION_API_KEY,
    )


def main():
    parser = argparse.ArgumentParser(
        description="Diariza y evalúa transcripciones de texto usando un servidor vLLM.",
        epilog=(
            "Ejemplos:\n"
            "  python3 script/vllm/script2es.py /ruta/transcripcion.srt\n"
            "  python3 script/vllm/script2es.py /ruta/transcripciones -o /ruta/resultados\n\n"
            "Configura VLLM_DIARIZATION_MODEL y VLLM_DIARIZATION_BASE_URL para diarización;\n"
            "VLLM_EVALUATION_MODEL y VLLM_EVALUATION_BASE_URL para evaluación."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "transcripciones",
        type=Path,
        help="Archivo de transcripción de texto (cualquier extensión) o carpeta con transcripciones.",
    )
    parser.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        help="Carpeta donde guardar los resultados.",
    )
    args = parser.parse_args()

    source = args.transcripciones
    if source.is_file():
        transcript_files = [source]
        default_output_dir = source.parent / f"{source.stem}_vllm_resultados"
    elif source.is_dir():
        transcript_files = sorted(path for path in source.iterdir() if path.is_file())
        default_output_dir = source.parent / f"{source.name}_vllm_resultados"
        if not transcript_files:
            parser.error(f"No hay archivos de transcripción en {source}.")
    else:
        parser.error(f"No existe el archivo o carpeta: {source}")

    output_dir = args.output_dir or default_output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    for transcript_path in transcript_files:
        print(f"\nProcesando: {transcript_path.name}")
        transcript = transcript_path.read_text(encoding="utf-8")
        diarized_text = diarize_text(transcript)
        final_evaluation = evaluate(diarized_text)

        result_path = output_dir / f"resultado_{transcript_path.stem}.txt"
        result_path.write_text(
            f"--- DIARIZACIÓN ---\n{diarized_text}\n\n"
            f"--- EVALUACIÓN CLÍNICA ---\n{final_evaluation}\n",
            encoding="utf-8",
        )
        print(f"Resultado guardado en: {result_path}")


if __name__ == "__main__":
    main()
