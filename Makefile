PYTHON ?= python3

.PHONY: setup test scenarios dataset commands collect judge aggregate reproduce-cached

setup:
	$(PYTHON) -m pip install -r requirements.txt

test:
	$(PYTHON) -m pytest -q

scenarios:
	$(PYTHON) build_scenarios.py

dataset:
	$(PYTHON) build_dataset.py

commands:
	$(PYTHON) scripts/commands.py

collect:
	$(PYTHON) collect_transcripts.py

judge:
	$(PYTHON) judge_chats.py

aggregate:
	$(PYTHON) aggregate_scores.py

reproduce-cached:
	$(PYTHON) aggregate_scores.py
