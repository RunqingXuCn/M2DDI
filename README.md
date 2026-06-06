# M²DDI: A Unified Framework for Dynamic Multimodal Fusion in Drug-Drug Interaction Event Prediction

## Prerequisites

### 1. Download Pre-trained Dataset from MoleculeSTM

* **Action:** Visit the MoleculeSTM GitHub repository and download the necessary pre-trained data files as instructed in their documentation.

### 2. Download DrugBank Raw Data

* **Action:** Download the DrugBank 5.1.13 dataset from the official DrugBank website. Please note that you will likely need to create an account and agree to their license terms to access the data.

### 2. Download DDI Dataset

* **Action:** Visit the EmerGNN GitHub repository and download the files from the link they provided in their documentation.

## Training and Evaluation Pipeline

The following steps detail the process of pre-training, data processing, feature extraction, and the final model training and testing. Remember to update the paths in the scripts to match your local directory structure.

### Step 1: Pre-training

This step pre-trains the text information encoder, the molecular graph encoder, and their respective projection heads.

```bash
python pretrain.py
```

### Step 2: Process Drug Information
Use the get_ddi_drug_info.py script to process the raw DrugBank data into a format suitable for the model.

```bash
python get_ddi_drug_info.py
```

### Step 3: Generate Drug Embeddings
Use the get_drug_embed.py script to obtain the molecular graph features and text information features for each drug.

```bash
python get_drug_embed.py
```

### Step 4: Train and Test the Model
Finally, use the main.py script to train and test the model with the prepared data and embeddings.

```bash
python main.py
```