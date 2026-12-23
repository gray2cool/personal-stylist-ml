# Use Python 3.11/3.12 slim for full wheel compatibility with PyTorch, ONNXRuntime, and Transformers
FROM python:3.11-slim

# Prevent Python from writing .pyc files and enable unbuffered logs
ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1

# Set working directory inside the container
WORKDIR /app

# Install minimal system dependencies required by OpenCV / Pillow / rembg
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Copy and install Python dependencies first (caches layer unless requirements.txt changes)
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu && \
    pip install --no-cache-dir -r requirements.txt

# Copy application code, trained model weights, and trend centroids
COPY src/ ./src/
COPY models/ ./models/
COPY data/trends_db.json ./data/trends_db.json

# Create runtime directories for uploaded/processed closet images
RUN mkdir -p data/raw data/processed

# Expose FastAPI default port (cloud platforms like Render/Railway/Cloud Run override $PORT automatically)
EXPOSE 8000

# Launch FastAPI with Uvicorn
CMD ["sh", "-c", "uvicorn src.api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
