from pathlib import Path
import pandas as pd
import spacy
import re
import sys
import matplotlib.pyplot as plt
from sklearn.feature_extraction.text import TfidfVectorizer

ruta_carpeta = Path(__file__).resolve().parent
ruta_completa = ruta_carpeta / "dataset_opiniones.csv"
carpeta_resultados = ruta_carpeta / "resultados" 
carpeta_resultados.mkdir(exist_ok=True)

lexicon_polaridad = {
    # Palabras positivas
    "excelente": 1.0, "bueno": 0.7, "buena": 0.7, "útil": 0.7, "claridad": 0.6,
    "amable": 0.6, "rápido": 0.6, "rapido": 0.6, "funcional": 0.6, "motiva": 0.6,
    "motivar": 0.6, "cómodo": 0.6, "seguro": 0.6, "correctamente": 0.6, "entender": 0.5,
    "actualizado": 0.5, "actualizar": 0.5, "responde": 0.5, "responder": 0.5, "disponible": 0.5,
    "entrega": 0.5, "entregar": 0.5, "saber": 0.5, "explicar": 0.6, "paciencia": 0.7,
    "dinámico": 0.6, "participativo": 0.6, "fomentar": 0.6, "acompañamiento": 0.7, "orientar": 0.6,
    "intuitivo": 0.7, "fácil": 0.6, "silencioso": 0.6, "iluminación": 0.5, "limpieza": 0.6,
    "resolver": 0.6, "disposición": 0.6, "reservar": 0.4,

    # Palabras negativas
    "horrible": -1.0, "frustrante": -0.7, "caer": -0.7, "problema": -0.7, "pésima": -0.7,
    "pésimo": -0.7, "error": -0.7, "inestable": -0.7, "imposible": -0.8, "confuso": -0.6,
    "contradictorio": -0.6, "malo": -0.6, "retraso": -0.6, "incómodo": -0.6, "deteriorada": -0.6,
    "deteriorar": -0.6, "interrumpir": -0.6, "ruido": -0.6, "larga": -0.5, "perder": -0.5,
    "faltar": -0.5, "demora": -0.5, "desactualizado": -0.5, "esperar": -0.4, "caro": -0.6,
    "lento": -0.6, "lentitud": -0.6,
}

try:
    nlp = spacy.load("es_core_news_sm", disable=["parser", "ner"])
except OSError:
    # si el modelo no está instalado (por ejemplo en un Codespace nuevo), se descarga solo
    from spacy.cli import download
    download("es_core_news_sm")
    nlp = spacy.load("es_core_news_sm", disable=["parser", "ner"])
NEGACIONES = {"no", "sin", "nunca", "nada", "tampoco", "jamás"}
STOPWORDS = set(nlp.Defaults.stop_words) - NEGACIONES


def exploracion_inicial(df):
    print("\n--Valores Vacíos--\n")
    print(df.isna().sum().to_string())

    print("\n--Conteo por Área--\n")
    print(df["area"].value_counts(dropna=False).to_string())

    print("\n--Conteo por Polaridad--\n")
    print(df["polaridad_referencia"].value_counts(dropna=False).to_string())

    print("\n--Promedio de palabras por comentario--\n")
    cantidad_palabras = df["comentario"].fillna("").astype(str).str.split().str.len()
    promedio_palabras = cantidad_palabras.mean()
    print(promedio_palabras)

    return df


def limpieza(texto):
    if not isinstance(texto, str):
        return ""

    text_limpio = texto.lower()
    text_limpio = re.sub(r"https?://\S+|www\.\S+", " ", text_limpio)  # Elimina enlaces
    text_limpio = re.sub(r"\d+", " ", text_limpio)  # Elimina números
    text_limpio = re.sub(r"[^\w\sáéíóúüñ]", " ", text_limpio)  #elimina signos

    doc = nlp(text_limpio)
    tokens = []
    for tok in doc:
        lema = tok.lemma_.strip().lower()
        if not lema or len(lema) <= 1:
            continue
        if lema in STOPWORDS:
            continue
        tokens.append(lema)

    return " ".join(tokens)


def comparar(df):
    df = df.copy()
    df["comentario_limpio"] = df["comentario"].apply(limpieza)

    print("\n--Comparación entre comentarios--\n")
    comparacion = df[["comentario", "comentario_limpio"]].head(5)
    print(comparacion.to_string(index=False))

    return df


def top_terminos(textos, top_n = 15) :
    textos_limpios = textos.fillna("").astype(str)
    if textos_limpios.str.strip().eq("").all():
        return pd.DataFrame(columns=["termino", "tfidf_promedio"])

    vectorizador = TfidfVectorizer(ngram_range=(1, 2))
    matriz = vectorizador.fit_transform(textos_limpios)
    puntajes = matriz.mean(axis=0).A1
    terminos = vectorizador.get_feature_names_out()

    df_tfidf = pd.DataFrame({"termino": terminos, "tfidf_promedio": puntajes})
    return df_tfidf.sort_values("tfidf_promedio", ascending=False).head(top_n)


def extraer_palabras_clave_tfidf(df) -> None:
    negativos = df[df["polaridad_referencia"].fillna("").astype(str).str.lower() == "negativa"]["comentario_limpio"]
    top_negativos = top_terminos(negativos, top_n=15)

    #top 15 terminos que mas aparecen
    plt.figure(figsize=(10, 6))
    plt.barh(top_negativos["termino"][::-1], top_negativos["tfidf_promedio"][::-1])
    plt.title("Top 15 términos en comentarios negativos")
    plt.xlabel("TF-IDF promedio")
    plt.tight_layout()
    plt.savefig(carpeta_resultados / "top15_terminos_negativos.png", dpi=150)
    plt.close()

    #comparación por área (top 5 términos por área en subplots)
    areas = df["area"].dropna().unique()
    if len(areas) > 0:
        fig, axes = plt.subplots(len(areas), 1, figsize=(10, 3 * len(areas)), sharex=False)
        if len(areas) == 1:
            axes = [axes]

        for ax, area in zip(axes, areas):
            textos_area = df[df["area"] == area]["comentario_limpio"]
            top_area = top_terminos(textos_area, top_n=5)
            ax.barh(top_area["termino"][::-1], top_area["tfidf_promedio"][::-1])
            ax.set_title(f"Área: {area}")
            ax.set_xlabel("TF-IDF promedio")

        plt.tight_layout()
        plt.savefig(carpeta_resultados / "top5_terminos_por_area.png", dpi=150)
        plt.close()

def puntuar(texto_limpio):
    puntaje = 0.0
    ventana = 3 
    tokens = texto_limpio.split()

    for i, palabra in enumerate(tokens):
        if palabra not in lexicon_polaridad:
            continue

        peso = lexicon_polaridad[palabra]
        inicio = max(0, i - ventana)
        contexto_previo = tokens[inicio: i]

        if any(neg in contexto_previo for neg in NEGACIONES):
            peso *= -0.8

        puntaje += peso

    if puntaje > 0.20:
        etiqueta = "Positiva"
    elif puntaje < -0.20:
        etiqueta = "Negativa"
    else:
        etiqueta = "Neutra"

    return etiqueta

def evaluar_lexicon(df):
  df = df.copy()
  df["polaridad_lexicon"] = df["comentario_limpio"].apply(puntuar)

  ref_normalizado = df["polaridad_referencia"].fillna("").astype(str).str.strip().str.lower()
  pred_normalizado = df["polaridad_lexicon"].str.strip().str.lower()

  coincidencia = (ref_normalizado == pred_normalizado).mean() * 100
  print(f"\n--Coincidencia con polaridad_referencia: {coincidencia:.2f}%--\n")
  print(pd.crosstab(ref_normalizado, pred_normalizado, rownames=["Referencia"], colnames=["Lexicon"]))

  errores = df[ref_normalizado != pred_normalizado]
  print(f"\n--Casos donde difiere ({len(errores)})--\n")
  print(
      errores[[
          "comentario",
          "comentario_limpio",
          "polaridad_referencia",
          "polaridad_lexicon",
      ]].to_string(index=False)
  )

  return df

class Tee:
    #Permite escribir lo mismo en la consola y en un archivo.
    def __init__(self, *flujos):
        self.flujos = flujos

    def write(self, texto):
        for f in self.flujos:
            f.write(texto)

    def flush(self):
        for f in self.flujos:
            f.flush()


def main():
    with open(carpeta_resultados / "resultados.txt", "w", encoding="utf-8") as archivo:
        consola = sys.stdout
        sys.stdout = Tee(consola, archivo)
        try:
            df = pd.read_csv(ruta_completa)
            df = exploracion_inicial(df)
            df = comparar(df)
            extraer_palabras_clave_tfidf(df)
            evaluar_lexicon(df)
        finally:
            sys.stdout = consola


if __name__ == "__main__":
    main()