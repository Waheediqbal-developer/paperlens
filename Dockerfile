FROM python:3.12-slim
RUN useradd -m -u 1000 app
USER app
ENV PATH=/home/app/.local/bin:$PATH FASTEMBED_CACHE_PATH=/home/app/.cache/fastembed
WORKDIR /home/app/paperlens
COPY --chown=app requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt
COPY --chown=app paperlens ./paperlens
COPY --chown=app index ./index
COPY --chown=app papers/papers.json ./papers/papers.json
COPY --chown=app static ./static
COPY --chown=app index.py .
# Pre-download models so the container starts fast
RUN python -c "from paperlens.models import embedder, reranker; embedder('BAAI/bge-small-en-v1.5'); reranker('Xenova/ms-marco-MiniLM-L-6-v2')"
EXPOSE 8000
CMD ["uvicorn", "index:app", "--host", "0.0.0.0", "--port", "8000"]
