import argparse
import csv
from pathlib import Path


def extract_normalized_columns(input_path: Path, output_path: Path) -> int:
    if input_path.resolve() == output_path.resolve():
        raise ValueError("Input and output paths must be different")

    with input_path.open("r", newline="", encoding="utf-8") as input_file:
        reader = csv.DictReader(input_file)
        fields = reader.fieldnames or []
        normalized_fields = [field for field in fields if field.endswith("_norm")]
        if not normalized_fields:
            raise ValueError(f"No columns ending in '_norm' found in {input_path}")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=normalized_fields)
            writer.writeheader()
            rows_written = 0
            for row in reader:
                writer.writerow({field: row[field] for field in normalized_fields})
                rows_written += 1
    return rows_written


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract columns ending in '_norm' from a CSV file."
    )
    parser.add_argument("input_csv", type=Path, help="CSV file to read")
    parser.add_argument(
        "-o", "--output", type=Path,
        help="output CSV (default: <input>_normalized.csv beside the input)",
    )
    args = parser.parse_args()
    output_path = args.output or args.input_csv.with_name(
        f"{args.input_csv.stem}_normalized.csv"
    )
    try:
        count = extract_normalized_columns(args.input_csv, output_path)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))
    print(f"Wrote {count} rows to {output_path}")


if __name__ == "__main__":
    main()