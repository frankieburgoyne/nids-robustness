from nids.load import load_csvs, to_parquet, read_parquet

def test_load_strips_column_names(tmp_path): # Test that leading/trailing spaces in column names are stripped
    p = tmp_path / "a.csv"
    p.write_text(" Flow Duration , Label \n10,BENIGN\n")
    assert list(load_csvs([p]).columns) == ["Flow Duration", "Label"]

def test_load_makes_floats_float32(tmp_path): # Test that float columns are converted to float32
    p = tmp_path / "a.csv"
    p.write_text("x,Label\n1.5,BENIGN\n2.5,BENIGN\n")
    assert load_csvs([p])["x"].dtype == "float32"

def test_load_concatenates_files(tmp_path): # Test that multiple CSV files are concatenated correctly
    for name in ("a.csv", "b.csv"):
        (tmp_path / name).write_text("x,Label\n1.0,BENIGN\n")
    df = load_csvs([tmp_path / "a.csv", tmp_path / "b.csv"])
    assert len(df) == 2 and list(df.index) == [0, 1]

def test_parquet_roundtrip(tmp_path): # Test that saving to and reading from Parquet preserves the DataFrame
    p = tmp_path / "a.csv"
    p.write_text("x,Label\n1.5,BENIGN\n")
    df = load_csvs([p])
    to_parquet(df, tmp_path / "a.parquet")
    assert read_parquet(tmp_path / "a.parquet").equals(df)