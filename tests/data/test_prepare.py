import pandas as pd

from recipes_rag.data.prepare import main


def test_main_returns_error_code_on_invalid_dataset(tmp_path):
    csv_path = tmp_path / "bad.csv"
    pd.DataFrame({"title": ["x"]}).to_csv(csv_path, index=False)
    assert main(["--csv", str(csv_path), "--data-dir", str(tmp_path / "data")]) == 1
