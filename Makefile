.PHONY: reformat
reformat:
	black */*.py

.PHONY: test
test:
	cd test && pytest test*.py

.PHONY: install
install:
	python3 -m pip install .

.PHONY: whl
whl:
	apt install -y python3.8-venv
	python3 -m venv venv
	. venv/bin/activate
	python3 -m pip install build
	python3 -m build

.PHONY: install_gdown
install_gdown:
	@if command -v gdown >/dev/null 2>&1; then \
		echo "gdown is already installed"; \
	elif command -v uv >/dev/null 2>&1; then \
		uv tool install gdown; \
	elif command -v pipx >/dev/null 2>&1; then \
		pipx install gdown; \
	else \
		python3 -m pip install gdown; \
	fi

.PHONY: download
download: install_gdown
	mkdir -p ./stereoigev/models/ && cd ./stereoigev/models/ &&  \
	gdown 16e9NR_RfzFdYT5mPaGwpjccplCi82C2e
