.PHONY: setup test install-pre-commit format display-config download-datasets help

setup:
	@uv sync --locked
	@make install-pre-commit

test:
	@uv run pytest tests/ -v -p no:warnings

install-pre-commit:
	@echo "Installing pre-commit hooks..."
	@if command -v pre-commit > /dev/null 2>&1; then \
		pre-commit install; \
	else \
		echo "pre-commit not found; running it via uvx..."; \
		uvx pre-commit install; \
	fi
	@echo "pre-commit hooks installed."

format:
	@pre-commit run --all-files
	@echo "Just to be sure, we're running ruff again..."
	@uvx ruff check --fix src/
	@uvx ruff format src/

display-config:
	@uv run python evaluation.py -h

download-datasets:
	@echo "Downloading all available datasets..."
	@echo "Downloading earnings21 dataset..."
	@uv run python common/download_dataset.py --dataset-name earnings21 --generate-only
	@echo "Downloading msdwild dataset..."
	@uv run python common/download_dataset.py --dataset-name msdwild --generate-only
	@echo "Downloading icsi-meetings dataset..."
	@uv run python common/download_dataset.py --dataset-name icsi-meetings --generate-only
	@echo "Downloading ali-meetings dataset..."
	@uv run python common/download_dataset.py --dataset-name ali-meetings --generate-only
	@echo "Downloading aishell-4 dataset..."
	@uv run python common/download_dataset.py --dataset-name aishell-4 --generate-only
	@echo "Downloading american-life dataset..."
	@uv run python common/download_dataset.py --dataset-name american-life --generate-only
	@echo "Downloading ava-avd dataset..."
	@uv run python common/download_dataset.py --dataset-name ava-avd --generate-only
	@echo "Downloading callhome dataset..."
	@uv run python common/download_dataset.py --dataset-name callhome --generate-only
	@echo "All datasets have been downloaded successfully."

help:
	@echo "Usage: make <target>"
	@echo "Targets:"
	@echo "  setup: Install dependencies and pre-commit hooks"
	@echo "  test: Run tests"
	@echo "  install-pre-commit: Install pre-commit hooks"
	@echo "  format: Run formatting and linting"
	@echo "  display-config: Display configuration"
	@echo "  download-datasets: Download all available datasets"