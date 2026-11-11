# What's in the team ZIP

```text
Medical_ASL_Team_Starter/
├── README.md                  How to set up Python, run the examples, and read the data.
├── FILE_MAP.md                Explains the files included in this ZIP.
├── requirements.txt           The NumPy version used to load clips and run the examples.
├── asl_starter/
│   ├── __init__.py             Marks this folder as a Python package.
│   ├── common.py               Shared helpers for reading files and checking their hashes.
│   ├── config.py               Python definitions for labels, landmark order, and groups.
│   └── loader.py               Loads and checks clips and builds batches or SVM features.
├── config/
│   ├── labels.json             Maps 20 label IDs to signs and gives the score column order.
│   └── schema_v1.json          Lists landmarks, array shapes, data types, and mask fields.
├── dataset/
│   ├── index.json              Connects each clip to its label, split, signer ID, and file.
│   └── inputs/*.npz            60 processed clips. Each stores coordinates, masks, and frame times.
└── examples/
    ├── temporal_batch.py      Helmut's example. Pads clips and shows the Conv1D input shape.
    └── svm_summary.py         Bhavya's example. Builds a matrix with 2,548 features per clip.
```

The project prepared the clips from ASL Citizen videos with MediaPipe Holistic. Each sampled frame has 91 two-dimensional landmarks for the hands, body, and face. The coordinates use the shoulder midpoint as the origin and shoulder distance as the scale. Masks mark which points are usable. `loader.py` uses the Python definitions in `config.py`, and teammates can use the JSON files to look up the format and label order.
