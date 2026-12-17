VENV_PATH = venv

DATA_PATH = data/raw
INDEX_PATH = data/processed
SEARCH_OUTPUT = data/output

SIMPLE_QUESTION = ""
QUESTIONS_DATASET_PATH = data/datasets/dataset_docs.json

CHUNK_SIZE = 1500
NUMBER_OF_SOURCES = 10

FLAGS = PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1 VIRTUAL_ENV=$(VENV_PATH) UV_PROJECT_ENVIRONMENT=$(VENV_PATH)


run: install clean_index index search_dataset

debug: install
	$(FLAGS) uv run python -m pdb -m src.retrieval_system

re: fclean run

install:
	@ $(FLAGS) uv sync

index: install clean_index
	@ $(FLAGS) uv run retrieval-system index \
	--max_chunk_size $(CHUNK_SIZE) --input_folder $(DATA_PATH) --output_folder $(INDEX_PATH)

search: install
	@ $(FLAGS) uv run retrieval-system search $(SIMPLE_QUESTION) \
	--k $(NUMBER_OF_SOURCES) --index_folder $(INDEX_PATH)

search_dataset: install
	@ $(FLAGS) uv run retrieval-system search_dataset \
	--dataset_path $(QUESTIONS_DATASET_PATH) --k $(NUMBER_OF_SOURCES) --index_folder $(INDEX_PATH) --save_directory $(SEARCH_OUTPUT)

clean:
	rm -rf .mypy_cache .ruff_cache
	find ./$(PROJECT) | grep -E "(__pycache__|\.pyc$$)" | xargs rm -rf

clean_index:
	rm -rf $(INDEX_PATH)

clean_search:
	rm -rf $(SEARCH_OUTPUT)

fclean: clean clean_index clean_search
	rm -rf $(VENV_PATH)

lint: install
	@ $(FLAGS) uv run flake8 src
	@ $(FLAGS) uv run mypy src --warn-return-any --warn-unused-ignores \
	--ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict: install
	@ $(FLAGS) uv run flake8 src
	@ $(FLAGS) uv run ruff check src
	@ $(FLAGS) uv run mypy --strict src

.PHONY = \
	run debug re install \
	index search search_dataset \
	clean clean_index clean_search fclean \
	lint lint-strict
