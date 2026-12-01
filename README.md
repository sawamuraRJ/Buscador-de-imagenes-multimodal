```markdown
# Buscador multimodal de imágenes

Explora imágenes usando inteligencia artificial. Escribe lo que quieres encontrar o sube una imagen como referencia: el sistema analizará el contenido y mostrará las coincidencias más similares de la colección.

La aplicación permite elegir entre **Gemma** y **OpenCLIP**, dos modelos multimodales que convierten textos e imágenes en vectores para compararlos. La búsqueda se realiza con índices **FAISS HNSW**, que ayudan a encontrar resultados similares de forma eficiente.

## ¿Qué puedes hacer?

- Buscar imágenes con una descripción en lenguaje natural.
- Subir una imagen y encontrar otras visualmente parecidas.
- Cambiar entre los modelos Gemma y OpenCLIP.
- Ver las imágenes originales, sus miniaturas y una puntuación de similitud.

## Tecnologías

- **FastAPI** para la API y el servidor web.
- **EmbeddingGemma 2** y **OpenCLIP** para generar embeddings de texto e imagen.
- **FAISS HNSW** para la búsqueda vectorial.
- **Pillow** para cargar imágenes y crear miniaturas.
- **HTML, CSS y JavaScript** para la interfaz.

## Organización del proyecto

Los archivos y datos de cada modelo se mantienen separados:

- **Gemma:** `gemma/codigos`, `gemma/scripts` y `gemma/data`, donde se guardan las imágenes, las miniaturas y el índice.
- **OpenCLIP:** `openclip/codigos` y `openclip/img-busqueda`, donde se guardan las imágenes, los embeddings, el índice y el manifiesto.

Las miniaturas de OpenCLIP se crean automáticamente al mostrar los resultados. También puedes generarlas en lote:

~~~bash
python openclip/img-busqueda/src/generar_thumbnails.py
~~~

## Instalación

Instala las dependencias del proyecto:

~~~bash
pip install -r requirements.txt
~~~

## Ejecución local

Inicia la API y la página web:

~~~bash
uvicorn gemma.codigos.api:app --reload
~~~

Abre [http://127.0.0.1:8000](http://127.0.0.1:8000) en tu navegador. La documentación interactiva de la API está disponible en [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs).

## Datos y modelos

Para realizar búsquedas, cada modelo necesita sus imágenes, su índice FAISS y los archivos que relacionan los resultados con las imágenes. Estos datos ocupan espacio y pueden no estar incluidos en el repositorio de GitHub.

La primera vez que se usa OpenCLIP, se descargan los pesos de `ViT-B-32` si todavía no están guardados en la caché local.
```

Para que las búsquedas funcionen, el proyecto necesita tener disponibles las imágenes, los índices FAISS y los archivos de rutas de cada modelo. Estos datos pueden ocupar bastante espacio y no necesariamente están incluidos en GitHub.

La primera vez que se ejecuta, OpenCLIP descarga sus pesos `ViT-B-32` si todavía no están en la caché local.
```
