"""Exception hierarchy: entry points catch `RecipesRagError` and let anything else surface as a bug."""


class RecipesRagError(Exception):
    """Base class for expected, user-facing failures."""


class DownloadError(RecipesRagError):
    """The dataset could not be downloaded or the download is incomplete."""


class DatasetFormatError(RecipesRagError):
    """Input data does not match the expected RecipeNLG layout."""
