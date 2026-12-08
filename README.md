# Tool-Augmented Foundation Model

### Turn a text-only LLM into one that can handle images, audio, and graphs

## About The Project

A pretrained text-only LLM plans the answer. Specialist models, exposed as tools, do the seeing, hearing, and graph work. Together they behave like a multimodal model: the language model decides which expert to call, then writes the reply from that expert's output.

The system is three services: a **chatbot**, a **model service**, and a **frontend**.

> \[!IMPORTANT\]
> In-progress, may introduce breaking changes

### Highlights

- **Multimodal through tools**: images, audio, and graphs are handled by specialist models the LLM can call
- **Microservice layout**: chatbot, model service, and frontend each run on their own
- **AWS deployment**: the UI is an S3 website, the chatbot runs on EC2, media is stored in S3, and state lives in Postgres

## Architecture

```mermaid
flowchart TB
  user[Browser]

  subgraph s3box [Amazon S3]
    fe[Frontend]
    media[Media artifacts]
  end

  subgraph ec2box [Amazon EC2]
    bot[Chatbot]
    agent[LangChain agent]
    pgchat[("Postgres")]
  end

  subgraph mssvc [Model service]
    ms[Inference API]
    pgjob[("Postgres")]
  end

  sm[Amazon SageMaker]

  user --> fe
  fe -->|"prompt stream"| bot
  bot --- agent
  bot --> pgchat
  bot -->|"images, audio, CSV"| media
  bot -.-> ms
  ms --> pgjob
  ms -.-> sm
```

Solid arrows are the path that runs today. Dashed arrows are the inference split still being built.

1. **Frontend**
   Vite and React chat UI. A production build is published to an S3 website. The browser streams prompts to the chatbot (`/prompt/submit`, `/prompt/stream`).
1. **Chatbot on EC2**
   FastAPI API plus a Celery worker. A [LangChain](https://www.langchain.com/) agent (Gemini `gemini-3.1-flash-lite`) plans, calls tools, and streams the reply. Postgres with pgvector stores prompts, events, and NetworkX function embeddings. S3 stores images, audio, and CSV the user should see or download. Redis on the same host queues worker jobs.
1. **Model service and SageMaker**
   Separate inference API and worker, with its own Postgres `job` table. This service is the path to [Amazon SageMaker](https://aws.amazon.com/sagemaker/) endpoints for hosted expert models. Expert weights still load inside the chatbot. Wiring the chatbot through model service to SageMaker is the next step.

## Models used as tools

The agent picks a tool. The tool loads the model below. Weights download on first use under the chatbot pretrain-models directory.

| Modality | Tool                              | Model                                                                                                 | Task                                                       |
| -------- | --------------------------------- | ----------------------------------------------------------------------------------------------------- | ---------------------------------------------------------- |
| Audio    | `audio_to_text`                   | [Whisper tiny](https://huggingface.co/openai/whisper-tiny) (`openai/whisper-tiny`)                    | Transcribe speech                                          |
| Image    | `classify_image`                  | [EfficientNet-B0](https://huggingface.co/google/efficientnet-b0) (`google/efficientnet-b0`)           | ImageNet classification                                    |
| Image    | `classify_image_by_label`         | [CLIP ViT-B/32](https://huggingface.co/openai/clip-vit-base-patch32) (`openai/clip-vit-base-patch32`) | Zero-shot match against labels you supply                  |
| Image    | `image_segmentation`              | [FastSAM-s](https://docs.ultralytics.com/models/fast-sam/) (`FastSAM-s.pt`)                           | Segment an image into components                           |
| Graph    | `knowledge_graph_link_prediction` | [ULTRA](https://huggingface.co/mgalkin/ultra_3g) (`mgalkin/ultra_3g`)                                 | Zero-shot tail prediction on a knowledge graph             |
| Graph    | `get_networkX_relevant_function`  | Gemini Embedding (`gemini-embedding-001`)                                                             | Find an allowlisted NetworkX function for a graph question |

These tools prepare data or publish files, without a neural model. `build_graph_from_csv` turns an edge-list CSV into a graph. `networkX_function_executer` runs the function the embedding tool retrieved. `preview_csv_media` shows CSV rows. `publish_media_for_display` uploads a file to S3 so the UI can show it.

## Repository layout

```text
.
├── chatbot/         # Chat API, LangChain agent, Celery worker, Postgres, Redis
├── model-service/   # Inference API, worker, Postgres, Redis
├── frontend/        # Vite + React UI
├── scripts/         # S3 website deploy
└── .github/CONTRIBUTE.md
```

| Service         | Role                                             | Local URL               | Postgres | Redis  |
| --------------- | ------------------------------------------------ | ----------------------- | -------- | ------ |
| `chatbot`       | Chat API. The UI calls this service.             | `http://localhost:8000` | `5432`   | `6379` |
| `model-service` | Inference jobs. `GET /health` and a `job` table. | `http://localhost:8001` | `5433`   | `6380` |
| `frontend`      | Chat UI.                                         | `http://localhost:5173` | —        | —      |

## Getting started

Python 3.11+, [uv](https://docs.astral.sh/uv/), Node.js 24, and Docker.

```bash
git clone https://github.com/ntgbaoo/tool-augmented-foundation-model.git
cd tool-augmented-foundation-model
uv sync --directory chatbot
uv sync --directory model-service
npm install --prefix frontend
```

Environment files, Compose, and the Make targets (`make chatbot`, `make model-service`, `make frontend`) are in the [contributing guide](.github/CONTRIBUTE.md).

## License

Distributed under the GNU Affero General Public License v3.0. See [LICENSE](LICENSE).
