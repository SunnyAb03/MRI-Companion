# MRI Companion

MRI Companion is a local research prototype for exploring rectal cancer MRI reports. It extracts structured findings from PDF pages, generates a plain-language summary and supports questions about the report.

**Research use only.** Outputs can be wrong. Use synthetic examples. The demo uses a shared local account and has no authentication or clinical access controls. Keep both services on localhost. Do not use it for diagnosis, treatment decisions or personal prognosis.

## Version and research scope

This is the enhanced implementation developed after the study. It includes selective retrieval, shorter responses, output checks and PubMed links. Historical manuscript scores cannot be attributed to this version without rerunning the evaluation. The repository does not contain participant data, private evaluation records, the original study database or third-party illustrations. The interface includes a text glossary.

## Before running

- Use Python 3.12 and Node.js 20 with npm. Local retrieval uses a CPU model and requires additional disk space and memory.
- Copy the root environment template to a local .env file. Keep credentials out of source control.
- PDF page images and summary inputs are sent to OpenAI. Chat sends the question, extracted fields and any retrieved excerpts to the selected provider. API use may incur charges.
- Successful uploads, filenames, summaries and chat history persist locally in the upload directory and SQLite database. Docker uses persistent volumes. Use a dedicated test environment with synthetic PDFs.

## Run locally on Windows

From the repository root in PowerShell, create the configuration once.

    Copy-Item .env.example .env

Set OPENAI_API_KEY for extraction, summarisation and OpenAI chat. Set GOOGLE_API_KEY for Gemini or GLM_API_KEY for ZhipuAI if used. Select OpenAI in the browser if that is the only configured provider. Model identifiers in backend/agents.py depend on provider availability and account access.

Start the API in the first terminal.

    cd backend
    py -3.12 -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000

Start the interface from the repository root in a second terminal.

    cd frontend
    npm ci
    npm run dev -- --port 5173 --strictPort

Open http://localhost:5173 and check http://127.0.0.1:8000/health. Upload a synthetic PDF, check the extracted values against the original and select a configured chat provider.

## Optional literature retrieval

Retrieval is enabled by default. Without an index, the system can answer without literature. Check the health endpoint for the warm-up state and chat metadata for actual use. Set RAG_ENABLED=false to disable retrieval.

The catalogue in backend/rag/catalog.json lists titles, DOIs and PubMed IDs for 26 publications. Only metadata is included. Review applicable access and reuse terms before processing articles or sharing derived data.

1. To reproduce the enhanced local corpus layout, supply lawfully obtained full texts in literature_pdf at the repository root as 18.pdf, 19.pdf, 20.pdf and 21.pdf. Check each against the corresponding catalogue entry. Omit files to use abstracts where available. The number of chunks and rankings may differ.
2. Run the following from backend with the API stopped.

       .\.venv\Scripts\python.exe -m rag.build_index

3. Restart the API. The builder retrieves missing abstracts from Europe PMC by PMID, checks DOI matches and downloads BAAI/bge-m3 on first use. An unavailable source aborts the build before replacing the index. The local index defaults to backend/rag_data/index.npz.

The local search computes cosine similarity over normalised BGE-M3 vectors. Patient-facing concept queries use a subset of catalogue IDs 3, 5 and 18–21, a candidate pool of up to 30 chunks, a 0.48 similarity cutoff, and up to three selected excerpts. Report questions, safety-sensitive requests and administrative questions use rule-based routing. These English heuristics can misclassify questions. Source links resolve only to retrieved records. An identifier match does not establish that a claim is supported. Check the cited material independently.

## Checks

Run from backend with the same virtual environment.

    .\.venv\Scripts\python.exe -m unittest -v test_release

The tests use synthetic inputs, mock provider calls and tiny test vectors. They check the HTTP flow, routing, retrieval and rendering without incurring API charges. Run npm run build in frontend for a production build.

## Optional Docker setup

After configuring .env, run docker compose up --build from the root. The service ports are bound to the loopback interface. For an abstract-only index in the Docker volume, run docker compose run --rm backend python -m rag.build_index and restart the backend. Local indexes and container volumes are separate. Docker startup has not been verified for this release.
