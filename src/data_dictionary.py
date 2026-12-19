"""Enrich the published BAF schema with observed values from Base.csv."""
from pathlib import Path
import pandas as pd
import yaml

def main():
    with open("configs/config.yaml") as f:
        cfg = yaml.safe_load(f)
    path = Path("reports/data_dictionary.csv")
    dictionary = pd.read_csv(path)
    for col in ["observed_dtype", "observed_values"]:
        dictionary[col] = dictionary[col].astype("object")
    df = pd.read_csv(cfg["data"]["raw_path"])
    if set(df.columns) != set(dictionary["variable"]):
        raise ValueError("Dataset columns differ from the documented BAF schema.")
    for i, row in dictionary.iterrows():
        values = df[row["variable"]]
        valid = values.dropna()
        dictionary.loc[i, "observed_dtype"] = str(values.dtype)
        dictionary.loc[i, "explicit_null_count"] = values.isna().sum()
        dictionary.loc[i, "observed_unique_count"] = values.nunique()
        if pd.api.types.is_numeric_dtype(valid):
            dictionary.loc[i, "observed_values"] = f"{valid.min()} to {valid.max()}"
        else:
            dictionary.loc[i, "observed_values"] = ", ".join(sorted(valid.astype(str).unique()))
    dictionary.to_csv(path, index=False)
    print(f"Verified and enriched {len(dictionary)} variables.")

if __name__ == "__main__":
    main()
