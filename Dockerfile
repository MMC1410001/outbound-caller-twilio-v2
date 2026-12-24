FROM python:3.11-slim

# Prevent Python from writing .pyc files and buffering stdout
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

WORKDIR /app

# Create non-root user
RUN addgroup --system appgroup && adduser --system --ingroup appgroup appuser

# Install system dependencies (safe defaults)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Copy requirements first (better caching)
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY . .

# Set ownership
RUN chown -R appuser:appgroup /app

# Create and set ownership for Hugging Face cache directories
ENV XDG_CACHE_HOME=/home/appuser/.cache
ENV HF_HOME=/home/appuser/.cache/huggingface
ENV HUGGINGFACE_HUB_CACHE=/home/appuser/.cache/huggingface/hub
RUN mkdir -p /home/appuser/.cache/huggingface/hub \
    && chown -R appuser:appgroup /home/appuser/.cache

# Switch to non-root user
USER appuser

# Default command (adjust if entry file is different)
CMD ["python", "main.py", "start"]
