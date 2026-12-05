FROM python:3.11-slim

# Install uv binary from official Astral image
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

WORKDIR /workspace

# Install system utilities needed for building packages
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    git \
    && rm -rf /var/lib/apt/lists/*

# Copy configuration and lockfile first to maximize cache hits
COPY pyproject.toml uv.lock ./

# Install project dependencies into system environment using uv
RUN uv pip install --system --no-cache -e ".[dev,api]"

# Copy source repository
COPY . .

CMD ["pytest"]
