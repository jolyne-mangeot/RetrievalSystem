
from json import JSONDecodeError, load
from pathlib import Path

from bm25s import BM25
from bm25s.tokenization import Tokenizer
from pydantic import ValidationError

from .models import (
    MinimalSource,
    QuestionsDataset,
    StudentSearchResults,
    UnansweredQuestion,
)


def recover_dataset(dataset_path: str, data_type: type[UnansweredQuestion],
                    exception: type[Exception]) -> QuestionsDataset:
    """For a given file path, recover its content and parse it into a rag
    dataset objects before returning it.

    Can raise the given exception if the file is inaccessible or contains
    faulty data.
    """
    try:
        with open(dataset_path, 'r') as file:
            data: dict[str, list[dict[str, str]]] = load(file)
        if list(data.keys()) != ["rag_questions"]:
            raise ValueError(
                "Extra keys are forbidden in the dataset queries files.")
        queries: QuestionsDataset = QuestionsDataset(rag_questions=[
            data_type(**question)
            for question in data["rag_questions"]])
    except (FileNotFoundError, PermissionError, ValueError, KeyError,
            ValidationError, JSONDecodeError) as error:
        raise exception(
            "An exception occured during the opening of the input dataset "
            f"{dataset_path}: {error}")
    return queries


def recover_index_retriever(index_path: str, exception: type[Exception]
                            ) -> BM25:
    """Simply call and return the creation of a BM25 object from the BM25s
    library in a try except block to centralize error messages and keep the
    pipeline functions clear.

    Can raise a SearchError if the loading is impossible due to missing/faulty
    files.
    """
    try:
        return BM25.load(index_path, load_corpus=True)
    except (FileNotFoundError, PermissionError, JSONDecodeError):
        raise exception(
            "The index could not be loaded from the given path. Make sure no "
            "file were deleted or run `make index`.")


def recover_tokenizer(index_path: str, exception: type[Exception]
                      ) -> Tokenizer:
    """Initialize a new tokenizer object using the vocabulary file located in
    the given folder, and configure it with the utility function, so it is
    essentially identical to the one trained during the indexing of the raw
    data. Return the created tokenizer.

    Can raise the given exception if the vocab file is inaccessible.
    """
    try:
        tokenizer: Tokenizer = Tokenizer()
        tokenizer.load_vocab(index_path)
        return tokenizer
    except (FileNotFoundError, PermissionError, JSONDecodeError):
        raise exception(
            "An error occured while recovering the trained tokenizer from the "
            f"index. Make sure the file {index_path} is accessible, or run "
            "the `make index` command.")


def recover_chunks_information(index_path: str, exception: type[Exception]
                               ) -> list[MinimalSource]:
    """Open the chunk details JSON file from the index folder created during
    the indexing pipeline to create a list of ChunksInfo object containing
    the data necessary to locate every chunk created from their source file.

    Can raise the given exception if the file is inaccessible or contain faulty
    data.
    """
    try:
        with open(index_path + "chunk_details.json", 'r') as file:
            return [MinimalSource(**data) for data in load(file)]
    except (FileNotFoundError, PermissionError, JSONDecodeError,
            ValidationError):
        raise exception(
            "An error occured during the parsing of the chunk_info "
            "JSON file. Make sure it hasn't been modified since the "
            "last run of `make index`")


def save_dataset(dataset_path: str, save_directory: str,
                 results: StudentSearchResults,
                 exception: type[Exception]) -> str:
    """Save out into a JSON file the given results base model, within the
    save directory and with the name of the source dataset. Can
    accord to a student search results object with or without answers and
    save them in the according folder. Return the final file path.

    Can raise the given exception if the file path is inaccessible.
    """
    if save_directory.endswith("/") is False:
        save_directory += "/"
    try:
        Path(save_directory).mkdir(parents=True, exist_ok=True)
        save_directory += dataset_path.rsplit("/", 1)[-1]
        with open(save_directory, 'w') as file:
            print(results.model_dump_json(indent=4), file=file)
    except PermissionError:
        raise exception(
            f"The output dataset path {save_directory} could not be accessed. "
            "Make sure the designated subfolders are either empty, or don't "
            "contain an inaccessible file with the same name.")
    return save_directory
