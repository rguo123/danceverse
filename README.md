# danceverse

| Directory | What's in it |
|---|---|
| [`data_upload/`](data_upload/) | Scrapes dance videos off YouTube, compresses them, uploads to the `danceverse` R2 bucket with a metadata CSV. |
| [`visualizer/`](visualizer/) | Local research tool for evaluating the nearest-neighbour search engine: 2D projection of the embeddings, click a point to watch the video and its neighbours side by side. `cd visualizer && ./run.sh` |
