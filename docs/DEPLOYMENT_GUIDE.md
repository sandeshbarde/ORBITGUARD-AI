# Deployment Guide

ORBITGUARD AI supports local execution, Streamlit Community Cloud, Docker containers, and Google Cloud Run.

## 1. Local Deployment
```powershell
.\.venv\Scripts\Activate.ps1
python scripts/run_dashboard.py
```
Access the dashboard at `http://localhost:8501`.

## 2. Streamlit Community Cloud
1. Push the repository to GitHub (ensure `data/raw/` large datasets are not committed if they exceed GitHub limits; use `.gitignore`).
2. Connect the repository in [share.streamlit.io](https://share.streamlit.io).
3. Set **Main file path** to `dashboard/app.py` and **Python version** to `3.11`.
4. Ensure `requirements.txt` is at the repository root.

## 3. Docker Deployment
Create a `Dockerfile` in the project root:
```dockerfile
FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
RUN pip install --no-cache-dir -e .

EXPOSE 8501
CMD ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
```
Build and run:
```bash
docker build -t orbitguard-ai .
docker run -p 8501:8501 orbitguard-ai
```

## 4. Google Cloud Run
```bash
gcloud builds submit --tag gcr.io/<PROJECT_ID>/orbitguard-ai
gcloud run deploy orbitguard-ai \
  --image gcr.io/<PROJECT_ID>/orbitguard-ai \
  --platform managed \
  --port 8501 \
  --memory 2Gi \
  --cpu 2 \
  --allow-unauthenticated
```

## 5. Security Considerations
- **No Secrets in Code**: Use `.env` (see `.env.example`) or Cloud Run environment variables/Secret Manager.
- **Read-Only Advisory**: The dashboard is strictly advisory and does not expose maneuver-commanding endpoints.
- **Network Access**: For internal mission-control deployments, restrict Cloud Run ingress or enable Identity-Aware Proxy (IAP).
