
from fire import Fire

from .index import IndexingError, index
from .search import SearchError, search, search_dataset


def print_error(error: Exception) -> None:
    """Utility function printing the given error name's and message with
    styling.
    """
    print(f"\n\033[1m\033[38;5;196m{error.__class__.__name__}:\033[0m\n"
          + str(error))


class CommandCall:
    """class CommandCall

    Simple class with no attribute used by the Fire library to launch different
    pipelines from the CLI. Give access to the following operations:

    ### Methods:
    - index
    - search
    - search_dataset
    """

    def index(
            self, max_chunk_size: int = 2000, input_folder: str = "data/raw",
            output_folder: str = "data/processed") -> None:
        """From a given input folder, ingest and create chunk from its
        files' content with a maximum size of max_chunk_size. When the indexing
        is done, save its content to the output folder using the BM25s library.
        """
        index(max_chunk_size, input_folder, output_folder)

    def search(
            self, query: str, k: int = 10,
            index_folder: str = "data/processed") -> None:
        """For a given query, calculate and print the k most accurate sources
        from the index to answer it. The index folder must be created prior
        using the index method.
        """
        search(query, k, index_folder)

    def search_dataset(
            self, k: int = 10, dataset_path: str = (
                "data/datasets/dataset_docs.json"),
            index_folder: str = "data/processed",
            save_directory: str = "data/output/") -> None:
        """Run the search functions on a given dataset filled with queries
        using the index folder, listing out k sources to best answer each and
        saving the result in a JSON file in the save directory. Require the
        index pipeline to be ran prior.
        """
        search_dataset(k, dataset_path, index_folder, save_directory)


def main() -> None:
    """Main function of the retrieval-system module calling the index, search
    or search_dataset pipelines based on execution arguments.
    """
    try:
        Fire(CommandCall())
    except (IndexingError, SearchError) as error:
        print_error(error)
    except KeyboardInterrupt:
        print("\n\033[3mLeaving program early.\033[0m")


if __name__ == "__main__":
    main()
