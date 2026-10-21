# =============================================================================
# FactoryMind: Industrial Predictive Maintenance & NLP Pipeline
# Production Dockerfile
# =============================================================================

FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logging
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

WORKDIR /app

# Install system dependencies (C-libraries for OpenCV, build tools)
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements first to leverage Docker layer caching
COPY requirements.txt /app/requirements.txt

# Upgrade pip and install Python dependencies
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Pre-download required NLTK corpora (punkt, stopwords, wordnet) for offline execution
RUN python -c "import nltk; [nltk.download(pkg, quiet=True) for pkg in ['punkt', 'punkt_tab', 'stopwords', 'wordnet', 'omw-1.4']]"

# Copy all project source code, data, tests, and runners
COPY . /app/

# Default entrypoint runs the complete end-to-end FactoryMind pipeline
CMD ["python", "Run/run_all.py"]
