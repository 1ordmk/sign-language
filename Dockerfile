# Multi-stage Dockerfile for Hand Sign Recognition
# Optimized for ARM64 (M4 Mac compatible)

# Stage 1: Python Backend
FROM python:3.11-slim as backend

# Install system dependencies for OpenCV and MediaPipe
RUN apt-get update && apt-get install -y \
    libgl1-mesa-glx \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    libgstreamer1.0-0 \
    libgstreamer-plugins-base1.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy backend code
COPY backend/ ./backend/
COPY models/ ./models/
COPY dataset/processed/ ./dataset/processed/

WORKDIR /app/backend

# Expose backend port
EXPOSE 8000

# Stage 2: Node.js Frontend Build
FROM node:18-alpine as frontend-build

WORKDIR /app

# Copy package files
COPY frontend/package*.json ./

# Install dependencies
RUN npm ci --only=production

# Copy frontend source
COPY frontend/ .

# Build frontend
RUN npm run build

# Stage 3: Production
FROM nginx:alpine as production

# Copy backend from stage 1
COPY --from=backend /app /app

# Copy frontend build from stage 2
COPY --from=frontend-build /app/build /usr/share/nginx/html

# Copy nginx configuration
COPY nginx.conf /etc/nginx/nginx.conf

# Install Python in production image
RUN apk add --no-cache python3 py3-pip

# Install Python runtime dependencies
RUN pip3 install --no-cache-dir uvicorn fastapi python-multipart

# Copy startup script
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

EXPOSE 80 8000

ENTRYPOINT ["/docker-entrypoint.sh"]
