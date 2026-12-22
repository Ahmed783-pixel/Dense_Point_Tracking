## Intro
In this directory, you'll find the entire GraSP dataset with all frames sampled at 30fps and the corresponding annotations for surgical phase recognition, surgical step recognition, surgical instrument segmentation, and surgical atomic visual action detection. We also provide a lighter version with frames sampled at 1fps and their corresponding annotations.

- The extracted frames at 30fps are stored in the "frames" directory. These are the preprocessed frames, and inside the directory, you'll find a README file with further details.

- The corresponding annotations are stored in the "annotations" directory. This directory also contains a README file with further details on annotation format.

- We also offer the lighter dataset, the raw videos, and the raw frames. Check the other links in the repo. 

## Motion-based phase classification

Use the project root in the robotics-cv-v4 container. Edit config.py before
starting a run. TRAIN_CASE = "CASE004" looks for numbered JPEGs directly under
case004_frames/. The matching long-term annotation JSON is selected by case.
Using an official test case such as CASE050 for training is a custom split,
not an official benchmark. TEST_CASE must be different.

Run the motion_data_create notebook, then Model Train, or equivalently:

    ./cv python -u motion_pipeline.py train --smoke
    ./cv python -u motion_pipeline.py train && ./cv python -u train_phase.py

Only run one writer per case. The motion command builds manifests/<case>_train.csv
and resumes verified exports in Alltracker/motion_data/<case>/. It selects 16
successive available JPEGs (not necessarily adjacent source frame numbers).
Speed uses the endpoint ID difference divided by IDs per second, estimated from
the median spacing of GraSP's one-second annotation keys. Override FRAME_ID_RATES
if source timing is known. Re-export after changing timing. Sampling prefers exact
labels and spreads remaining targets across time. Inferred endpoints require
matching bracketing labels. Overlapping clips are not independent observations.

Training validates the complete manifest before optimization. Each epoch saves
last.pt, history.csv and run settings under checkpoints/phase_classifier/<case>/.
Restart the same command to resume; EPOCHS is the desired total. For a separate
experiment with the same case, choose a different CHECKPOINT_DIR.

Once the test JPEGs are available, run ./cv python -u motion_pipeline.py test
and then Model Evaluation.ipynb. The evaluation uses exact endpoints only and
reports metrics on the selected subset, not all GraSP test surgeries.

Offline pipeline tests: ./cv env OMP_NUM_THREADS=2 python -m unittest test_phase_pipeline

## Project Folder Structure

```text
Project/
├── Alltracker/                  # Dense point tracking framework
├── annotations/                 # Surgical phase annotations
├── case004_frames/              # Extracted surgical video frames
├── __pycache__/                 # Python-generated cache files
│
├── annotations.tar.gz           # Compressed annotation dataset
├── config.py                    # Case selection and experiment settings
├── motion_pipeline.py           # Direct JPEG to planar Parquet workflow
├── manifests/                   # Selected clips and their label sources
│
├── clip_handler.py              # Video clip extraction and processing
├── construct_video              # Video reconstruction
├── lookup_builder.py            # Dataset lookup and indexing
├── motion_tokens.py             # Motion token generation
├── phase_model.py               # Surgical phase classification architecture
├── plot_motion_group.py         # Motion group visualization
├── train_phase.py               # Model training and optimization
│
├── Model Train.ipynb            # Model training and checkpointing
├── Model Evaluation.ipynb       # Separate held-out surgery evaluation
├── motion_data_create.ipynb     # Motion dataset generation notebook
│
├── index.html                   # Project webpage
├── style.css                    # Webpage styling
└── README.txt                   # Project documentation
```
## Architecture 
<img width="2280" height="980" alt="motion_transformer_graph" src="https://github.com/user-attachments/assets/fa7714c9-fdb2-48b0-adb9-6f59f6cc2703" />


