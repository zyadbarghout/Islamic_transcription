FROM node:22-alpine AS frontend
WORKDIR /app/frontend-live
COPY frontend-live/package.json frontend-live/package-lock.json ./
RUN npm ci
COPY frontend-live/ ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app
COPY pyproject.toml uv.lock ./
RUN pip install --no-cache-dir uv && uv sync --locked --no-default-groups --no-cache
COPY . /app
COPY --from=frontend /app/frontend-live/dist /app/frontend-live/dist
ENV PYTHONPATH=/app/backend PATH=/app/.venv/bin:$PATH
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
