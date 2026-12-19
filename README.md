# StudyMate AI

A document-grounded study assistant built with FastAPI, Gemini API, NumPy vector search, and a responsive HTML/CSS/JavaScript frontend.
**Live Link** : https://studymateai-frontend-drqy.vercel.app/

## Features
- Upload PDF and TXT study documents.
- Extract text and split it into overlapping chunks.
- Create Gemini embeddings and persist vectors in `backend/data/index.json`.
- Retrieve relevant chunks with cosine similarity.
- Generate grounded answers with Gemini and show source references.
- Manage documents through API endpoints and the web UI.

## Project structure
```text
StudyMate-AI/
├── backend/
│   ├── main.py
│   ├── rag.py
│   ├── schemas.py
│   ├── requirements.txt
│   ├── requirements-dev.txt
│   ├── .env.example
│   ├── Procfile
│   ├── data/
│   └── tests/
└── frontend/
    └── index.html
```

## Local setup (Windows / VS Code)

1. Install Python 3.11 or newer.
2. Open this project folder in VS Code.
3. Open the terminal and run:

```powershell
cd backend
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
copy .env.example .env
```

4. Open `backend/.env` and add your Gemini API key from Google AI Studio:

```env
GEMINI_API_KEY=your-real-key
CHAT_MODEL=gemini-3.8-flash
EMBED_MODEL=gemini-embedding-001
ALLOWED_ORIGINS=http://127.0.0.1:5500,http://localhost:5500
```

5. Start the API:

```powershell
uvicorn main:app --reload
```

6. Open `http://127.0.0.1:8000/health` and confirm `api_key_set` is `true`.
7. Open `http://127.0.0.1:8000/docs` to test the endpoints.
8. In VS Code, right-click `frontend/index.html` and choose **Open with Live Server**. The page expects the backend at `http://127.0.0.1:8000`.

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | API information |
| GET | `/health` | Health and index status |
| GET | `/documents` | List indexed documents |
| POST | `/documents` | Add plain text through JSON |
| POST | `/upload` | Upload PDF or TXT |
| POST | `/ask` | Ask a question using RAG |
| DELETE | `/documents/{title}` | Delete a document |

### Example `/ask` request

```json
{
  "question": "Explain the main concept in chapter one.",
  "top_k": 4
}
```

## Run tests

From the `backend` directory:

```powershell
pytest -v
```

Tests cover API routes and validation. They do not call Gemini.

## GitHub safety

- `.env` and the virtual environment are ignored by Git.
- Never commit or share your Gemini API key.
- Keep the API key only in backend environment variables.

## Deployment

### Railway backend
1. Push the project to GitHub.
2. Create a Railway project from the GitHub repository.
3. Set the service Root Directory to `backend`.
4. Set the start command to:

```bash
uvicorn main:app --host 0.0.0.0 --port $PORT
```

5. Add `GEMINI_API_KEY`, `CHAT_MODEL`, and `EMBED_MODEL` in Railway Variables.
6. Generate a public domain and test `/health` and `/docs`.

For persistent uploaded documents across redeployments, attach a Railway Volume mounted at `/app/data` and set the service's working directory to `/app/backend`, or configure the data path to the mounted volume. Without persistent storage, local filesystem uploads may be lost when the service is redeployed or its instance is replaced.

### Vercel frontend
1. In `frontend/index.html`, change `API_URL` to your Railway domain (no trailing slash).
2. Set Railway's `ALLOWED_ORIGINS` to your Vercel site URL.
3. Import the GitHub repository into Vercel.
4. Set the Root Directory to `frontend`.
5. Choose Other as the framework preset and deploy.

## Notes
- Scanned PDFs that contain only images need OCR; this version supports text-based PDFs.
- This is a compact learning project. The JSON index is suitable for a small demo, not a multi-user production knowledge base.
- Gemini model availability can change. If a model returns a model-not-found error, choose a currently available model in Google AI Studio and update the matching environment variable.
