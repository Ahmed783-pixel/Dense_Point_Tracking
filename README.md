## Intro
In this directory, you'll find the entire GraSP dataset with all frames sampled at 30fps and the corresponding annotations for surgical phase recognition, surgical step recognition, surgical instrument segmentation, and surgical atomic visual action detection. We also provide a lighter version with frames sampled at 1fps and their corresponding annotations.

- The extracted frames at 30fps are stored in the "frames" directory. These are the preprocessed frames, and inside the directory, you'll find a README file with further details.

- The corresponding annotations are stored in the "annotations" directory. This directory also contains a README file with further details on annotation format.

- We also offer the lighter dataset, the raw videos, and the raw frames. Check the other links in the repo. 

## Project Folder Structure

```text
Project/
├── Alltracker/                  # Dense point tracking framework
├── annotations/                 # Surgical phase annotations
├── case004_frames/              # Extracted surgical video frames
├── __pycache__/                 # Python-generated cache files
│
├── annotations.tar.gz           # Compressed annotation dataset
├── CASE004.mp4                  # Input surgical video
│
├── clip_handler.py              # Video clip extraction and processing
├── construct_video              # Video reconstruction
├── lookup_builder.py            # Dataset lookup and indexing
├── motion_tokens.py             # Motion token generation
├── phase_model.py               # Surgical phase classification architecture
├── plot_motion_group.py         # Motion group visualization
├── train_phase.py               # Model training and optimization
│
├── Model Train.ipynb            # Model training and evaluation notebook
├── motion_data_create.ipynb     # Motion dataset generation notebook
│
├── index.html                   # Project webpage
├── style.css                    # Webpage styling
└── README.txt                   # Project documentation
```
## Architecture 
<img width="2280" height="980" alt="motion_transformer_graph" src="https://github.com/user-attachments/assets/fa7714c9-fdb2-48b0-adb9-6f59f6cc2703" />


