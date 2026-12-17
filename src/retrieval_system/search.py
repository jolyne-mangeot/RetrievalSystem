
from time import time

from bm25s import BM25
from bm25s.tokenization import Tokenizer
from pydantic import ValidationError
from tqdm import tqdm

from .models import (
    MinimalSearchResults,
    MinimalSource,
    QuestionsDataset,
    StudentSearchResults,
    UnansweredQuestion,
)
from .utils import (
    recover_chunks_information,
    recover_dataset,
    recover_index_retriever,
    recover_tokenizer,
    save_dataset,
)


class SearchError(Exception):
    """class SearchError, subclass of Exception

    Custom exception to be raised when any error occur during the search
    pipeline, to centralize error messages.
    """


def single_search(query: UnansweredQuestion, k: int, tokenizer: Tokenizer,
                  chunks: list[MinimalSource], retriever: BM25
                  ) -> MinimalSearchResults:
    """For a query, find the k most pertinent sources within the chunks of
    text created during the indexing pipeline to answer it.

    ### Parameters:
    - query: UnansweredQuestion => Question object containing a single question
    - k: int => number of source chunks to find that have the most shared key
    words with the query
    - tokenizer: Tokenizer | None => tokenizer loaded from the index folder and
    trained to its content, used to tokenize the query
    - chunks: list[MinimalSource] | None => list of every chunks' info from the
    index's corpus, used to create MinimalSource objects
    - retriever: BM25 => object of the BM25s library, used to apply the formula
    comparing the key words from the query to that of each chunk from the saved
    index and return the k best ones
    """
    query_tokens: list[list[str]] = tokenizer.tokenize(
        [query.question], return_as="tuple")
    try:
        results, scores = retriever.retrieve(
            query_tokens, show_progress=False, backend_selection="numba", k=k)
    except ImportError:
        raise SearchError(
            "The numba library is used to accelerate the handling of numpy "
            "arrays. Make sure it is installed by running `make install`.")

    sources: list[MinimalSource] = []
    for index in range(results.shape[1]):
        chunk: MinimalSource = chunks[results[0, index]]
        sources.append(MinimalSource(
            file_path=chunk.file_path,
            first_character_index=chunk.first_character_index,
            last_character_index=chunk.last_character_index,
            score=scores[0, index]))

    return MinimalSearchResults(
        question=query.question,
        question_id=query.question_id,
        retrieved_sources=sources)


def search(question: str, k: int, index_path: str) -> None:
    """Function called by the CommandCall class and directly receiving the
    user's arguments to parse them. Run a single search by using the run_search
    function and print out its result.

    Can raise a SearchError if the arguments are empty or non-positive.
    """
    if k <= 0:
        raise SearchError("The `k` argument must be a positive integer value "
                          "to obtain substantial resuls.")
    if index_path == "":
        raise SearchError("All input and output paths should contain at "
                          "least `.` to avoid files generating haphazardly.")
    if index_path.endswith("/") is False:
        index_path += "/"
    try:
        query: UnansweredQuestion = UnansweredQuestion(question=question)
    except ValidationError as error:
        raise SearchError(str(error))
    retriever: BM25 = recover_index_retriever(index_path, SearchError)
    tokenizer: Tokenizer = recover_tokenizer(index_path, SearchError)
    chunks: list[MinimalSource] = recover_chunks_information(
        index_path, SearchError)
    output: MinimalSearchResults = single_search(
        query, k, tokenizer, chunks, retriever)
    print(f"\nResult for the query: \033[1m{question}\033[0m")
    print("\n".join(f"{source.score:.5f}   {source.file_path} "
                    f"[{source.first_character_index}:"
                    f"{source.last_character_index}]"
                    for source in output.retrieved_sources))


def search_dataset(k: int, dataset_path: str, index_path: str,
                   save_directory: str) -> None:
    """Function called by the CommandCall class and directly receiving the
    user's arguments to parse them. Load all search tools and recover the list
    of questions from the dataset path, then call single searches to collect
    sources to answer each query. When done, save the output in a JSON file
    in the save directory.

    Can raise a SearchError if the arguments are empty or non-positive.
    """
    if k <= 0:
        raise SearchError("The `k` argument must be a positive integer value "
                          "to obtain substantial resuls.")
    if dataset_path == "" or index_path == "" or save_directory == "":
        raise SearchError("All input and output paths should contain at "
                          "least `.` to avoid files generating haphazardly.")
    if index_path.endswith("/") is False:
        index_path += "/"
    queries: QuestionsDataset = recover_dataset(
        dataset_path, UnansweredQuestion, SearchError)
    retriever: BM25 = recover_index_retriever(index_path, SearchError)
    tokenizer: Tokenizer = recover_tokenizer(index_path, SearchError)
    chunks: list[MinimalSource] = recover_chunks_information(
        index_path, SearchError)

    print(f"\nStarting search of all indexes to gather \033[1m{k}\033[0m "
          "sources for each question.")
    start: float = time()

    outputs: list[MinimalSearchResults] = []
    for query in tqdm(queries.rag_questions, desc="Searching index...",
                      unit=" queries"):
        outputs.append(single_search(query, k, tokenizer, chunks, retriever))
    search_results: StudentSearchResults = StudentSearchResults(
        k=k, search_results=outputs)
    print(f"Ended in: \033[1m{time() - start:.2f}s\033[0m\n")

    file_path: str = save_dataset(
        dataset_path, save_directory, search_results, SearchError)
    print("\033[38;5;112mDataset search done and saved in file "
          f"{file_path}\033[0m")
