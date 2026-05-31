# 🤖 AI Hiring Pipeline

A production-grade **AI-assisted resume screening and interview orchestration platform** built with **FastAPI**, **LangGraph**, **LangChain**, and **OpenAI / Gemini**.

---

## 🏗️ Architecture Overview

```
PDF Upload → LangGraph Pipeline → Structured JSON Response

START
  → parse_resume          (pdfplumber / PyPDF2 extraction)
  → extract_candidate_info (LLM + regex hybrid parsing)
  → score_resume          (deterministic scoring engine)
  → summarize_candidate   (AI summary + strengths/weaknesses)
  → decision_router       (score-based routing)
      ├── score < 40  → reject_node    → rejection email
      ├── 40–70       → screening_node → screening call email
      └── score > 70  → interview_node → questions + interview email
END
```

---

## 📁 Folder Structure

```
ai-hiring-pipeline/
│
├── app/
│   ├── main.py                    # FastAPI app, middleware, lifespan
│   ├── api/
│   │   └── routes.py              # POST /upload-resume, GET /candidates
│   ├── graph/
│   │   ├── nodes.py               # All LangGraph node functions
│   │   └── pipeline.py            # Graph wiring + run_hiring_pipeline()
│   ├── services/
│   │   ├── llm_client.py          # LLM factory (OpenAI / Gemini)
│   │   ├── pdf_parser.py          # PDF → text extraction
│   │   ├── resume_parser.py       # LLM + regex hybrid extraction
│   │   ├── scorer.py              # Deterministic scoring engine
│   │   ├── summarizer.py          # AI candidate summary
│   │   ├── interview_generator.py # AI interview question generator
│   │   └── email_service.py       # Email templates + simulated send
│   ├── models/
│   │   └── schemas.py             # All Pydantic models
│   ├── prompts/
│   │   └── email_templates/       # Jinja2 HTML email templates
│   │       ├── rejection.html
│   │       ├── screening.html
│   │       └── interview.html
│   ├── database/
│   │   └── connection.py          # SQLite async DB + init + save
│   └── utils/
│       ├── logger.py              # Structured JSON logger
│       ├── retry.py               # Async retry with exponential backoff
│       └── timer.py               # Node execution timer
│
├── tests/
│   └── test_pipeline.py
├── requirements.txt
├── .env.example
└── README.md
```

---

## ⚡ Quick Start

### 1. Clone and navigate

```bash
git clone <your-repo>
cd ai-hiring-pipeline
```

### 2. Create virtual environment

```bash
python -m venv venv
source venv/bin/activate        # Linux / macOS
# venv\Scripts\activate         # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY (or GOOGLE_API_KEY for Gemini)
```

### 5. Run the server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

The API is now live at: **http://localhost:8000**

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/v1/upload-resume` | Upload PDF resume → full pipeline |
| `GET`  | `/api/v1/candidates` | List all processed candidates |
| `GET`  | `/api/v1/candidates/{trace_id}` | Get a specific candidate result |
| `GET`  | `/health` | Health check |
| `GET`  | `/docs` | Interactive Swagger UI |

---

## 📤 Sample cURL Requests

### Upload a resume (minimal)

```bash
curl -X POST http://localhost:8000/api/v1/upload-resume \
  -F "resume=@/path/to/resume.pdf"
```

### Upload a resume with a job description

```bash
curl -X POST http://localhost:8000/api/v1/upload-resume \
  -F "resume=@/path/to/resume.pdf" \
  -F "job_description=We are looking for a senior Python developer with FastAPI, PostgreSQL, and Docker experience. Knowledge of Kubernetes and AWS is a plus."
```

### List candidates

```bash
curl http://localhost:8000/api/v1/candidates?limit=10&offset=0
```

### Get specific candidate

```bash
curl http://localhost:8000/api/v1/candidates/abc123def456
```

---

## 📦 Sample API Response

```json
{
  "trace_id": "a1b2c3d4e5f6",
  "candidate_name": "Jane Smith",
  "email": "jane.smith@email.com",
  "phone": "+1-555-0123",
  "score": 82.5,
  "score_breakdown": {
    "skills_score": 36.0,
    "experience_score": 21.0,
    "projects_score": 12.0,
    "certifications_score": 13.5,
    "total": 82.5
  },
  "decision": "technical_interview",
  "summary": "Jane is a full-stack engineer with 7 years of experience...",
  "strengths": [
    "Strong Python and FastAPI expertise",
    "Solid cloud infrastructure experience (AWS)",
    "Multiple production-grade open source projects"
  ],
  "weaknesses": [
    "Limited machine learning exposure",
    "No Kubernetes certifications"
  ],
  "hiring_recommendation": "Strongly recommend for the senior backend role.",
  "interview_questions": {
    "easy": [
      "Explain the difference between async and sync Python.",
      "What is dependency injection in FastAPI?"
    ],
    "medium": [
      "Walk us through how you'd design a rate-limiter for a REST API.",
      "How did you handle database migrations in your e-commerce project?"
    ],
    "hard": [
      "Design a distributed job queue that processes 1M PDF uploads/day.",
      "How would you architect a multi-tenant SaaS with row-level isolation?"
    ]
  },
  "skills": ["Python", "FastAPI", "PostgreSQL", "Docker", "AWS", "React"],
  "years_of_experience": 7.0,
  "node_timings": {
    "parse_resume": 120.5,
    "extract_candidate_info": 2340.1,
    "score_resume": 0.8,
    "summarize_candidate": 1850.3,
    "decision_router": 0.2,
    "interview_node": 2100.7
  },
  "errors": []
}
```

---

## 🧠 Scoring Logic

| Category | Weight | How scored |
|----------|--------|-----------|
| Skills match | 40% | Ratio of JD skills found in resume |
| Work experience | 30% | Linear scale 0→10 years (capped) |
| Projects | 15% | Up to 5 projects, proportional |
| Certifications | 15% | Up to 5 certs, proportional |

**Decision routing:**
- Score < 40 → `rejected`
- Score 40–70 → `screening_call`
- Score > 70 → `technical_interview`

---

## 🔧 Switching LLM Providers

**OpenAI (default):**
```env
LLM_PROVIDER=openai
OPENAI_API_KEY=sk-...
LLM_MODEL=gpt-4o-mini
```

**Google Gemini:**
```env
LLM_PROVIDER=gemini
GOOGLE_API_KEY=...
LLM_MODEL=gemini-1.5-flash
```

---

## 🗄️ Database

The app uses **SQLite** by default with async access via `aiosqlite`.

To switch to **PostgreSQL**, install `asyncpg` and update `.env`:
```env
DATABASE_URL=postgresql+asyncpg://user:pass@localhost:5432/hiring_db
```
Then update `app/database/connection.py` to use `asyncpg` instead of `aiosqlite`.

---

## 📧 Email Integration

Emails are **simulated** (logged to stdout). To enable real sending, locate the `_simulate_send` function in `app/services/email_service.py` and replace the commented SMTP block with your provider credentials.

Supported providers with minor changes:
- SMTP (Gmail, Outlook, custom)
- SendGrid
- AWS SES
- Mailgun

---

## 🧪 Running Tests

```bash
pytest tests/ -v
```

---

## 📊 Observability

Every request is tagged with a `trace_id`. Each node's execution time is captured in `node_timings`. Logs are emitted as structured JSON, making them compatible with:
- **Datadog**
- **AWS CloudWatch**
- **ELK Stack (Elasticsearch + Logstash + Kibana)**
- **GCP Cloud Logging**

---

## 🚀 Production Deployment

### Docker

```bash
docker build -t ai-hiring-pipeline .
docker run -p 8000:8000 --env-file .env ai-hiring-pipeline
```

### Docker Compose

```yaml
version: "3.9"
services:
  api:
    build: .
    ports:
      - "8000:8000"
    env_file:
      - .env
    restart: unless-stopped
```

---

## 📄 License

MIT
