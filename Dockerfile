FROM python:3.13-slim
WORKDIR /app
COPY pyproject.toml ./
COPY src ./src
# Editable, so the app finds models/, samples/ and reports/ next to src/.
# PyTorch isn't installed: the finished network runs on ONNX Runtime.
RUN pip install --no-cache-dir -e .
COPY models ./models
COPY samples ./samples
COPY reports ./reports
RUN useradd --create-home app
USER app
EXPOSE 8000
CMD ["uvicorn", "boardsight.api:app", "--host", "0.0.0.0", "--port", "8000"]
