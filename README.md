El programa toma comentarios de encuestas universitarias guardadas en un csv. Este revisa nulos, volúmenes y longitud de textos, limpia y lematiza los comentarios con spaCy, extrae los términos clave negativos y por área con TF-IDF (y los muestra en figuras hechas con matplotlib), y estima el sentimiento con un diccionario y reglas de negación para compararlo con la polaridad establecida originalmente.

Para correr el programa, abrir el archivo Electiva.py y ejecutar desde alli.
