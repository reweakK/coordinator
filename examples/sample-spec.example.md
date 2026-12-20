# CSV Exporter Specification

Update the CSV exporter so that:

1. The output uses the header `full_name,score`.
2. Every row has exactly two fields (`full_name` and `score`).
3. Names containing commas (for example `Example, Alex` with score `42`) are properly CSV-quoted so the row parses back as two fields (`"Example, Alex",42`).
4. Add or update deterministic automated tests verifying both simple names and names containing commas.
