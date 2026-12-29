# Real-World OOD Evaluation Set

Add real smartphone photos or web screenshots of 8-puzzle boards to this folder to benchmark true out-of-distribution accuracy separately from the synthetic unseen-font evaluation suite (`data/synthetic_eval/`).

1. Place `.jpg`, `.jpeg`, `.png`, or `.webp` images directly in this folder (gitignored so personal photos stay local).
2. Copy `labels.example.json` to `labels.json` and list each image with its row-major ground-truth board (`0` = blank tile):

```json
{
  "boards": [
    {
      "id": "phone_01",
      "filename": "phone_01.jpg",
      "board": [1, 2, 3, 4, 0, 6, 7, 5, 8],
      "note": "desk lamp shadow, ~15 deg tilt"
    }
  ]
}
```

3. Run:

```bash
python scripts/run_benchmarks.py --include-gemini-eval
```

Results appear separately under **Real Photograph OOD Boards** in `docs/benchmarks/BENCHMARKS.md`.
