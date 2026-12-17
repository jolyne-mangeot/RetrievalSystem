
from glob import glob
from json import dump
from os import path
from time import time
from typing import cast

from bm25s import BM25
from bm25s.tokenization import Tokenizer
from chonkie import Document, Pipeline
from pydantic import BaseModel
from tqdm import tqdm

from .models import MinimalSource


class IndexingError(Exception):
    """class IndexingError, subclass of Exception

    Custom exception to be raised when any error occur during the indexing
    pipeline, to centralize error messages.
    """


class ChunkerIndexer(BaseModel):
    """class ChunkerIndexer, subclass of BaseModel

    Class made to contain all essential variables shared by the multiple
    indexing methods.

    ### Attributes:
    - chunk_size: int => maximum size in character for each chunk created
    by cutting the ingested files
    - input_folder: str => folder containing every data file to be ingested
    and cut in chunks during the indexing
    - output_folder: str => folder where BM25s' indexing will be saved,
    to be reloaded later by other pipelines
    - file_paths: list[str] => list of every python, markdown and CMakeLists
    files' path located in the input folder
    - corpus: list[str] => list of every chunk retrieved from each file listed
    above
    - chunks: list[ChunksInfo] => list of object referencing each chunk from
    the input folder without their text
    """
    chunk_size: int
    input_folder: str
    output_folder: str

    file_paths: list[str] = []
    corpus: list[str] = []
    chunks: list[MinimalSource] = []

    def get_files_list(self, file_ext: str) -> list[str]:
        """List all files' path with the given extensions using the glog
        function and return the result.
        """
        wildcard: str = self.input_folder + "**/**" + file_ext
        file_paths: list[str] = []
        for file_path in glob(wildcard, recursive=True):
            if path.isfile(file_path) is True and path.getsize(file_path) > 50:
                file_paths.append(file_path)
        return file_paths

    def chunking_pipeline(self, pipeline: Pipeline, type: str) -> None:
        """Recover the list of files with the given extension to cut into
        chunks using the provided Pipeline object. Append each chunk's text
        in the corpus attribute, and information in the chunks one.
        """
        file_paths: list[str] = self.get_files_list(type)
        self.file_paths.extend(file_paths)

        for file_path in tqdm(file_paths, desc=f"Chunking {type} files...",
                              unit=" files"):
            with open(file_path, 'r') as file:
                text: str = file.read()
            chunks: Document = cast(Document, pipeline.run(text))
            for chunk in chunks.chunks:
                self.corpus.append(
                    file_path.rsplit("/", 1)[1] + " " + chunk.text)
                self.chunks.append(MinimalSource(
                    file_path=file_path,
                    first_character_index=chunk.start_index,
                    last_character_index=chunk.end_index))

    def save_chunks_info(self) -> None:
        """Method dedicated to the saving of the chunks attribute into a JSON
        file placed in the output folder.

        Can raise an IndexingError.
        """
        try:
            with open(self.output_folder + "chunk_details.json", 'w') as file:
                dump([chunk.model_dump(exclude={"score"})
                      for chunk in self.chunks], file)
        except PermissionError:
            raise IndexingError(
                "A chunk_details.json file already exists or is "
                "inaccessible. Adapt the file's permissions or select "
                "another indexing destination to start over.")

    def index(self) -> None:
        """Cut every code file, then documentation files into chunks using the
        Chonkie library, then train a Byte-Pair Encoding tokenizer on the
        found files, before tokenizing the corpus of chunks to be passed into
        BM25s' indexer. Its output is saved in the output folder as well as
        the chunks' information for better retrieval and the tokenizer's
        specialized vocabulary.
        """
        md_pipeline: Pipeline = (
            Pipeline().process_with("markdown")
            .chunk_with("recursive", chunk_size=self.chunk_size))
        self.chunking_pipeline(md_pipeline, ".md")

        cmake_pipeline: Pipeline = (
            Pipeline().process_with("text")
            .chunk_with("recursive", chunk_size=self.chunk_size))
        self.chunking_pipeline(cmake_pipeline, "CMakeLists.txt")

        py_pipeline: Pipeline = (
            Pipeline()
            .chunk_with("code", chunk_size=self.chunk_size, language="python"))
        self.chunking_pipeline(py_pipeline, ".py")

        if len(self.file_paths) == 0:
            raise IndexingError("The raw data path doesn't lead to any actual "
                                "readable file. Nothing to do.")

        indexer: BM25 = BM25(backend="numba")
        tokenizer: Tokenizer = Tokenizer()
        indexer.index(tokenizer.tokenize(self.corpus, return_as="tuple"))
        try:
            indexer.save(self.output_folder)
            self.save_chunks_info()
            tokenizer.save_vocab(self.output_folder)
        except PermissionError:
            raise IndexingError(
                f"The given output folder {self.output_folder} could not be "
                "accessed. Please redirect it to another location or make "
                "sure the right permissions are given to the program")


def index(max_chunk_size: int, input_folder: str, output_folder: str) -> None:
    """Function called by the CommandCall class and directly receiving the
    user's arguments to parse them. When done, instantiate a ChunkerIndexer
    object and call its index method to ingest all files in the input folder,
    cut them each in chunks of the given maximum size in characters before
    attempting to save the result in the output folder to be used by the
    other pipelines.

    Can raise the IndexingError exception.
    """
    if 0 >= max_chunk_size > 2000:
        raise IndexingError("The `max_chunk_size` should be an int between 1 "
                            "and 2000 to obtain substantial results.")
    if input_folder == "" or output_folder == "":
        raise IndexingError("Both input and output paths should contain at "
                            "least `.` to avoid files generating haphazardly.")
    if input_folder.endswith("/") is False:
        input_folder = input_folder + "/"
    if output_folder.endswith("/") is False:
        output_folder = output_folder + "/"

    print(f"\nStarting Index of all data in input folder: {input_folder}, "
          f"creating chunks of text of size \033[1m{max_chunk_size}\033[0m.")
    start: float = time()

    ChunkerIndexer(chunk_size=max_chunk_size,
                   input_folder=input_folder,
                   output_folder=output_folder).index()

    print(f"Ended in: \033[1m{time() - start:.2f}s\033[0m\n")
    print("\033[38;5;112mIndexing done and saved in output folder: "
          f"{output_folder}\033[0m")
