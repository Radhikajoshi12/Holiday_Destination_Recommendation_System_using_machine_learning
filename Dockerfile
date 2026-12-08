
FROM python:3.10-slim

# Prevent Python from generating unnecessary bytecode
ENV PYTHONDONTWRITEBYTECODE=1

# Display application logs immediately
ENV PYTHONUNBUFFERED=1

# Create a non-root user
RUN useradd -m -u 1000 user

USER user

ENV HOME=/home/user
ENV PATH=/home/user/.local/bin:$PATH

WORKDIR $HOME/app

# Install dependencies
COPY --chown=user requirements.txt .

RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY --chown=user . .

# Hugging Face Spaces port
EXPOSE 7860

# Start Streamlit

CMD ["sh", "-c", "python clean_dataset.py && python build_training_data.py && python train_ranker.py && exec streamlit run app.py --server.port=7860 --server.address=0.0.0.0 --server.headless=true"]