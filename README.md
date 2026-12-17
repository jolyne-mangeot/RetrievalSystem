# System Retrieval

## Descriptions

When analysing large quantities of files and data for precise information, a simple keyword search can give us hundreds or thousands of results that lose their meaning. This is such case in which a retriever can help finding the most pertinent snippets to answer a question, exactly what this project does.

It implements 2 pipelines useful to gather and sort data as efficiently as possible:

- Indexing: ingest every file based on its extension and reduce its content first to chunks, then tokens to save space and reading speed.
- Searching: based on the resulting index, compare the weight of keywords between the questions asked and each chunk to retrieve the most compatible ones.

Keywords:

- `Retrieval`: refers to the retrieval of important information from a large dataset using an index and a formula, greatly reducing computation time.
- `chunking`: The cutting-up of raw data files into chunks of approximately-same size to use as source to later answer a given question.
- `TF-IDF`: Term Frequency–Inverse Document Frequency, a formula calculating first the number of document containing a word, then invert this number to calculate a score: the less a word in cited across all documents, the more value it will hold.
- `BM25`: Best Matching 25, another formula largely used in data retrieving: an improvement to the TF-IDF by taking the size of each document into account.

## Instructions

You can access this repository's content by first cloning it using this command in a terminal:

```bash
git git@github.com:jolyne-mangeot/RetrievalSystem.git
```

When done, a Makefile is provided to make using the project easier. **You must however change the environment path in the [Makefile](Makefile) to install temporary libraries where prefered**. Here are the rules you can use to later launch the program:

|Rule and usage|Effect|
|---|---|
|`make` or `make run`| Install dependencies if necessary and call sequentially clean_index, index, search_dataset and evaluate. |
|`make debug`| Same as run, but launch the program using the module pdb to help debugging the project. | `make debug` |
|`make install`| Check updates and install dependencies |
|`make index`| Run the indexing pipeline on a given folder |
|`make search`| Search and print source chunks for a question |
|`make search_dataset`| Run the searching pipeline on every question listed in the input file |
|`make clean`| Remove all cache files from the project. |
|`make clean_index`| Remove index cache data |
|`make clean_search`| Remove search result files |
|`make fclean`| Remove all cache files and the virtual environment. |
|`make re`| Call fclean and run, to reinstall dependencies. |
|`make lint`| Run flake8 and mypy with indulgent flags to check styling and typing. |
|`make lint-strict`| Run flake8 and mypy with strict flags. |

You can modify the provided Makefile to your need using the declared variables. Here's a breakdown of the customizable ones:

|Variable name|Effect|
|---|---|
|`VENV_PATH`| Where all dependencies will be installed (they use a lot of space) |
|`DATA_PATH`| Folder containing the raw data to ingest |
|`INDEX_PATH`| Where the index cache will be saved, doesn't take much space |
|`SEARCH_OUTPUT`| Where the search results JSON files will be saved for the questions datasets |
|`CHUNK_SIZE`| Maximum size in characters for the chunks created during the ingestion of the raw data |
|`NUMBER_OF_SOURCES`| Number of sources to list for each question |

### Example usage

For a given folder containing hundreds or thousands of files, modify the variables in the [Makefile](Makefile) to make sure the program will pick it up, and run the `make index` command. This progress bar should appear to let you know of the program running.

![](docs/indexing.png)

When the indexing is done, ask whichever question about the data first ingested by modifying the Makefile variable, and run `make search` or `make answer` for a list of pertinent sources, or a written answer respectively.

- Expected search output:

![](docs/search.png)

## Technical details

### System architecture

Each pipeline is given its own file with access to shared models and utility function, to keep a fluid data management. These models are also used to efficiently load and save information using the Pydantic library, for example this model below used to store all variables to locate a chunk of text:

```
class MinimalSource(BaseModel):
    file_path: str
    first_character_index: int
    last_character_index: int
    score: float = Field(default=0)
```

Functions are shared as much as possible between the pipelines, notably the search and search_dataset commands, while file loading was to be kept at a minimum, resulting in multiple short but efficient intermediate functions.

### Chunking strategy

While the core part of the chunk functions was provided by the Chonkie library, the classes it exports can be customized based on the data files. This is why the chunking of code and documentation files was separated using respectively a code chunker and a sentence chunker. Both these are specialized to common chunking needs and operate by searching sensical rupture points between functions, README sections or sentences while never surpassing the maximum chunk length.

The chunks created are then efficiently tokenized by a tokenizer pulled from the huggingface library and configured using their available classes. This breaks down the text by recognizing patterns to later reduce reading speed. The tokenized chunks are finally indexed using the BM25s library, ending the preparations for sources retrieval.

### Retrieval method

When the search pipelines start, the tokenizer, chunks' information and retriever are loaded from the index files and instantly put into action. The given query is tokenized using the same patterns as when the files were first ingested, and keywords are weighted using, again, the BM25s objects. This cumbersome operation gets reduced to mere seconds of runtime with the use of these tools, and satisfactory retrieval objectives were met.

### Performance analysis

These tests were run to retrieve **10** source chunks of **800** characters each for **100** questions.

The indexing takes overall 15 seconds to chunk the files, tokenize them and index them.

The searching of sources only takes around 1.5 seconds, and here are the details on accuracy:

- <u>Documentation files</u>

| Recall@**1**: **62.00%** | Recall@**3**: **79.00%** | Recall@**5**: **85.00%** | Recall@**10**: **88.00%** |
|-|-|-|-|

- <u>Python code files</u>

| Recall@**1**: **29.29%** | Recall@**3**: **46.46%** | Recall@**5**: **52.53%** | Recall@**10**: **62.63%** |
|-|-|-|-|

### Design decisions

## Resources

> [!NOTE]
> No AI was used in the making of this project. This means no code, documentation nor research was generated.

### Challenges faced

Building a retrieval system was entirely new to me, but I was quickly drawn to the system of indexing and retrieving as well as the optimization that comes with it. The documentation helped a lot understanding each step of the pipelines, but I had trouble understanding how to correctly handle different types of files as well as how to structure the index when it's saved.

I found HuggingFace's documentation on tokenizers and learnt how to configure one and train it, which greatly improved results, then spent some considerable time reducing file operations and repetitive code.

### Links

Raw data chunking and indexing:
- [Chonkie's chunkers documentation](https://docs.chonkie.ai/oss/chunkers/overview)
- [BM25s documentation and source code](https://github.com/xhluca/bm25s)
- [Using BM25s to save and load an index](https://github.com/xhluca/bm25s/blob/main/examples/save_and_reload_end_to_end.py)

Tokenizing:
- [Special tokens summarized](https://markaicode.com/special-tokens-cls-sep-pad-explained/)
- [HuggingFace's tokenizer documentation](https://huggingface.co/docs/tokenizers/main/guides/pipeline)
- [HuggingFace's available classes](https://huggingface.co/docs/tokenizers/main/en/api/python/tokenizer)
