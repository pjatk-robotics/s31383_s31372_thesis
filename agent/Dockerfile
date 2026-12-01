FROM python:3.12-slim

WORKDIR /agent

RUN apt-get update && apt-get install -y curl zstd ca-certificates && \
    curl -fsSL https://ollama.com/install.sh | sh && \
    rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN ollama serve & \
    sleep 5 && \
    ollama pull qwen2.5:7b

COPY . .

CMD ["sh", "-c", "ollama serve & sleep 3 && streamlit run ui.py --server.address=0.0.0.0"]