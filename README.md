## Table of Contents

- [Directory Structure](#directory-structure)
- [Data preprocessing](#data-preprocessing)
- [Code](#code)
- [Reproducing Research Results](#reproducing-research-results)

## Directory Structure
- `code/`: This directory contains the code used by the project.
- `data/`: This directory contains the data used for the project.

## Data preprocessing
1. Download the POI data: The POI data of Shinan District is obtained through the API provided by Gaode Map (https://www.amap.com/) in 2024, totaling 72,822 entries. The format is as follows:

| FID | type                 | longitude   | latitude   |
|-----|----------------------|-------------|------------|
| 0   | park                 | 120.316755  | 36.065545  |
| 1   | Office Building      | 120.330915  | 36.056544  |
| 2   | Specialized Hospital | 120.299525  | 36.066632  |
| 3   | Art Galleries        | 120.365854  | 36.067454  |
- Change the downloaded data from table format to POI Sequence , i.e. data/POI_sequence.
- File content: Including the RID, POI_sequence(RID: Street ID in Shinan District).

2. The Street View Imagery (SVI) dataset for Shinan District was collected via the Baidu Map API(https://lbs.baidu.com/) in 2024, containing a total of 18,503 images. Please ensure the data is stored in the data/images_15_new/ directory.
3. Executing `data/Data_Construction_new.py` to construct the PyG dataset and save it as a .pt file.
- Functionality: Performs POI and SVI feature extraction, constructs the spatial graph, and packages all data into a PyTorch Geometric (PyG) data object. 
- Output File: Saves the processed dataset to a .pt file (e.g., data/processed/street_nodes_data_word2vec_knn_clip.pt).
- File Content: Contains the graph structure and attributes, including:
  - Nodes: Street segments as graph nodes. 
  - Node Features: Initial multimodal features (extracted from POI sequences and SVI images) for each node. 
  - Edges: Spatial adjacency relationships between street segments. 
  - Labels: Functional zone category labels for each street segment.

## Code
### Environment Requirements
- Python version: Python 3.9.16
- Required libraries: pytorch  pytorch-geometric  numpy

### Code List
- `code/model/layers/GCNLayers.py`: Implements GraphSAGE-based layers to aggregate multi-scale neighborhood information and generate hop-level node representations.
- `code/model/layers/APNLayers.py`: Implements the Adaptive Propagation mechanism using a recursive gating unit to dynamically balance local homophily and long-range structural associations.
- `code/model/GAPN_model.py`: Defines the overall GAPN architecture, integrating GCN and APN layers within a dual-branch framework to fuse POI and street-view features.
- `code/train/GAPN_train.py`: The execution script for model training, handling the training loop, loss calculation, and optimization.
- `code/test/GAPN_test.py`: The execution script for model evaluation, performing inference on the test set to calculate performance metrics.

## Reproducing Research Results

1. **Data Preparation**:
   Load the raw data (POIs, SVI images, and road networks) into the `data/` directory.

2. **Data Construction**:
   Execute `data/Data_Construction_new.py` to process multimodal features, construct the spatial graph, and generate the PyG dataset (`.pt` file).

3. **Model Training & Evaluation**:
   Execute  `code/train/GAPN_train.py` to train the GAPN model and generate classification results.

4. **Results & Visualization**:
   Upon completion, the script automatically outputs:
   - **Metrics:** Classification accuracy and Kappa coefficient.
   - **Confusion Matrix:** Saved as a heatmap.
   - **Prediction:** The script generates a prediction file (e.g., `pred.txt`) containing the inferred labels. 
