.PHONY: all data test unit clean

PYTHON ?= python3
PROJECT_ROOT := $(shell cd .. && pwd)

all: unit data test

# Run fast unit tests (no training, ~5 seconds)
unit:
	cd $(PROJECT_ROOT) && $(PYTHON) -m unittest tests.test_unit_models -v

# Generate mock training data under data/
data:
	cd $(PROJECT_ROOT) && $(PYTHON) -m tests.generate_mock_data

# Run full train-and-infer test suite
test: data
	cd $(PROJECT_ROOT) && $(PYTHON) -m tests.test_train_and_infer

# Remove generated data and Python caches
clean:
	rm -rf data/
	rm -rf __pycache__/
	find . -type d -name '__pycache__' -exec rm -rf {} + 2>/dev/null || true
	find . -name '*.pyc' -delete 2>/dev/null || true
