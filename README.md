Sí, podrías dejarlo así, con los comandos separados y una nota sobre los datos:

```markdown
# Buscador multimodal de imágenes

Aplicación web que permite buscar imágenes por descripción o subiendo una imagen de referencia. Puedes elegir entre **Gemma** y **OpenCLIP** para encontrar imágenes visualmente o semánticamente similares.

## Organización del proyecto

Los archivos de cada modelo se mantienen separados:

- **Gemma:** código en `gemma/codigos`, scripts en `gemma/scripts` y datos en `gemma/data` (`images`, `thumbs` e `index`).
- **OpenCLIP:** código en `openclip/codigos` y archivos del conjunto de imágenes en `openclip/img-busqueda` (`dataset`, `embeddings` y `dataset_procesado`).

La API usa **FastAPI** y los índices vectoriales **FAISS HNSW** para buscar coincidencias. Las miniaturas de OpenCLIP se generan al mostrar los resultados. También puedes prepararlas en lote:

```bash
python openclip/img-busqueda/src/generar_thumbnails.py
```

## Instalación y ejecución

Instala las dependencias:

```bash
pip install -r requirements.txt
```

Inicia la aplicación:

```bash
uvicorn gemma.codigos.api:app --reload
```

Abre [http://127.0.0.1:8000](http://127.0.0.1:8000) en el navegador.

## Datos y modelos

Para que las búsquedas funcionen, el proyecto necesita tener disponibles las imágenes, los índices FAISS y los archivos de rutas de cada modelo. Estos datos pueden ocupar bastante espacio y no necesariamente están incluidos en GitHub.

La primera vez que se ejecuta, OpenCLIP descarga sus pesos `ViT-B-32` si todavía no están en la caché local.
```
