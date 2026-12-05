.PHONY: setup test data smoke tb

setup:   ## install: PyOmniTS submodule + Python environment (uv)
	git submodule update --init --recursive
	uv sync

test:    ## unit tests (synthetic sample) + data tests (once data/processed/ exists)
	uv run pytest -q

data:    ## data pipeline: data/raw/ -> data/interim/ -> data/processed/
	bash prepare_data.sh

smoke:   ## every study step with tiny budgets
	bash 00_smoke_test.sh

tb:      ## TensorBoard on the run folders
	uv run tensorboard --logdir results
