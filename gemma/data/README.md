# Datos locales de Gemma

Esta carpeta organiza los archivos que Gemma necesita para buscar imágenes. Los datasets, las imágenes, las miniaturas y los índices pueden ocupar mucho espacio, por eso Git los ignora y no se guardan en GitHub. Este README explica qué se guarda en cada subcarpeta cuando preparas el proyecto localmente.

## Carpetas

| Carpeta | Contenido y función |
| --- | --- |
| `images/` | Imágenes que se convierten en embeddings y se buscan. Puede incluir imágenes de COCO y la muestra seleccionada de Caltech-256. |
| `thumbs/` | Miniaturas JPEG que se muestran en la página web. Se generan al crear el índice. |
| `index/` | Índice FAISS HNSW (`hnsw.index`), relación entre identificadores y rutas (`paths.sqlite3`) e información del modelo (`model.json`). |
| `datasets/` | Copia de los datasets descargados para preparar las imágenes. Por ejemplo, Caltech-256 se usa como fuente para seleccionar imágenes que luego se guardan en `images/`. |

Las carpetas `images/`, `thumbs/` e `index/` se crean automáticamente al cargar la configuración. `datasets/` se crea al descargar Caltech-256.

## Preparar los datos de Gemma

Desde la raíz del repositorio, descarga una muestra de Caltech-256 y construye el índice:

```bash
python -m gemma.scripts.download_caltech256 --count 5000
python -m gemma.codigos.build_index
```

La API requiere que el índice y sus archivos de rutas estén disponibles en `index/` para iniciar las búsquedas. OpenCLIP mantiene sus datos por separado en `openclip/img-busqueda/`.
