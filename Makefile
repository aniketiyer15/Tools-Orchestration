.PHONY: dev test add-tool validate setup-envs lint

# Run development server
dev:
	cd backend && uvicorn src.main:app --reload --host 0.0.0.0 --port 8001

# Run tests
test:
	cd backend && python -m pytest tests/ -v

# Scaffold a new tool (usage: make add-tool NAME=my_tool)
add-tool:
	python scripts/create_tool.py --name $(NAME)

# Validate all SKILL.md files
validate:
	python scripts/validate_tools.py

# Install dependencies in shared venv
setup-envs:
	bash scripts/setup_envs.sh

install:
	python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# Lint
lint:
	cd backend && ruff check src/
