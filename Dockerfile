# Lightweight: no torch / petals / transformers, because the 405B brain lives
# on OpenRouter, not in this container. Fast build, runs on any free host.
FROM python:3.11-slim

WORKDIR /code

COPY ./requirements.txt /code/requirements.txt
RUN pip install --no-cache-dir --upgrade -r /code/requirements.txt

COPY . .

# Bind to the host's chosen port. Render/most PaaS set $PORT; default 7860 if unset.
# Shell form so ${PORT} expands at runtime.
CMD uvicorn main:app --host 0.0.0.0 --port ${PORT:-7860}
