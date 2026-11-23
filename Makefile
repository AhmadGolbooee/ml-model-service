.PHONY: install train test serve docker-build docker-run clean

install:
	pip install -r requirements-dev.txt

train:
	PYTHONPATH=src python -m mlservice.train

test:
	PYTHONPATH=src python -m pytest

serve:
	PYTHONPATH=src python -m mlservice

docker-build:
	docker build -t ml-model-service:latest .

docker-run:
	docker run --rm -p 8000:8000 ml-model-service:latest

clean:
	rm -rf models/*.joblib models/*.json .pytest_cache **/__pycache__
