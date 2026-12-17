
from typing import ClassVar
from uuid import uuid4

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)


class MinimalSource(BaseModel):
    """class MinimalSource, subclass of BaseModel

    Simple class made to store the variables needed to accurately save and
    load the chunk of a given file.

    ### Attributes:
    - file_path: str => exact relative path to reach the file ingested
    - first_character_index => character index in the file from which
    the chunk starts
    - last_character_index
    - score: float => float value for the source's pertinence compared to a
    query
    """
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")
    file_path: str
    first_character_index: int
    last_character_index: int
    score: float = Field(default=0)


class UnansweredQuestion(BaseModel):
    """class UnansweredQuestion, subclass of BaseModel

    Simple class made to store a single question with its unique ID.

    ### Attributes:
    - question: str  => question as text, must be longer than 10 characters
    - question_id: str => unique ID linked to the question, generated using
    uuid4 if not provided.
    """
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")
    question: str = Field(min_length=10, max_length=300)
    question_id: str = Field(default_factory=lambda: str(uuid4()))

    @staticmethod
    @field_validator("question", mode="after")
    def question_validator(question: str) -> str:
        if question.isprintable() is False or question.isdigit() is True:
            raise ValidationError("The given question must contain letters.")
        return question


class QuestionsDataset(BaseModel):
    """class QuestionsDataset, subclass of BaseModel

    Simple class made to store a dataset, with a list of questions to be
    answered by the student, or answered one usable as correction.

    ### Attribute:
    - rag_questions: list[UnansweredQuestion]
    """
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")
    rag_questions: list[UnansweredQuestion]


class MinimalSearchResults(BaseModel):
    """class MinimalSearchResults, subclass of BaseModel

    Simple class made to store a question with the sources found pertinent to
    answer it from the index.

    ### Attributes:
    - question: str
    - question_id: str => unique ID linked to the question
    - retrieved_sources: list[MinimalSource] => sources presended as their
    file path, starting and ending indexes
    """
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")
    question_id: str
    question: str = Field(min_length=10)
    retrieved_sources: list[MinimalSource]


class StudentSearchResults(BaseModel):
    """class StudentSearchResults, subclass of BaseModel

    Simple class made to store a list of questions with the sources found
    pertinent to answer it from the index. Used to store the search_dataset
    pipeline result and save it.

    ### Attributes:
    - search_results: list[MinimalSearchResults]
    - k: int => number of sources searched for each question
    """
    model_config: ClassVar[ConfigDict] = ConfigDict(extra="forbid")
    search_results: list[MinimalSearchResults]
    k: int = Field(gt=0)
