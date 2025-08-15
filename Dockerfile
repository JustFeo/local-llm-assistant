FROM python:3.11-slim

WORKDIR /app
COPY . /app
RUN pip install -e ".[dev]"

# default to help so people see usage
CMD ["llm-local", "--help"] 