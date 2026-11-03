"""Exception hierarchy: entry points catch `RecipesRagError` and let anything else surface as a bug."""


class RecipesRagError(Exception):
    """Base class for expected, user-facing failures."""


class DownloadError(RecipesRagError):
    """The dataset could not be downloaded or the download is incomplete."""


class DatasetFormatError(RecipesRagError):
    """Input data does not match the expected RecipeNLG layout."""


class DictionaryError(RecipesRagError):
    """The ingredient dictionary file is missing, unreadable or violates a validation rule."""


class ConfigError(RecipesRagError):
    """A setting is missing or invalid, or no AWS credentials resolve for a job that needs them."""


class IndexLoadError(RecipesRagError):
    """The sample and the tags cannot be loaded together (id mismatch, duplicate ids, blank title)."""


class DatabaseError(RecipesRagError):
    """The database is unreachable or the schema cannot be applied."""


class EmbeddingError(RecipesRagError):
    """An embedding model cannot be loaded or fails systemically (every recipe of a chunk)."""
