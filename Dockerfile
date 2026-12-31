FROM python:3.12-slim
WORKDIR /app
RUN pip install --no-cache-dir fastapi==0.115.12 uvicorn==0.34.3 jinja2==3.1.6 python-multipart==0.0.20 "psycopg[binary]==3.2.9"
COPY src/ ./src/
USER 65534:65534
CMD ["uvicorn","src.projects.app:app","--host","0.0.0.0","--no-access-log","--no-proxy-headers"]
