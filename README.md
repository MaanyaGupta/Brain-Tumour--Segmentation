# Brain Tumor Segmentation

This is a production-ready deep learning project for semantic segmentation of Brain Tumors from MRI scans. It uses a U-Net architecture built with TensorFlow/Keras and provides an end-to-end pipeline, ranging from training to deployment-ready inference scripts and a lightweight Flask application.

## Problem Statement
Brain tumors are severe, potentially fatal conditions. Magnetic Resonance Imaging (MRI) is widely used for brain diagnostics, providing non-invasive structural views. Manual segmentation of tumors from MRI slices is highly specialized, time-consuming, and prone to inter-obsever variability. The goal of this project is to automate the extraction of brain tumor regions (segmentation masks) from MRI images to assist clinicians with diagnostic analysis and surgical planning.

## Architecture (U-Net)
The model leverages a **U-Net** architecture. U-Net is a well-established Convolutional Neural Network (CNN) initially proposed for biomedical image segmentation. The network uses:
- **Encoder (Downsampling)**: Series of convolutions and max-pooling layers that capture context and extract deep features from the image.
- **Bottleneck**: The deepest layer that acts as a bridge containing the highest-level abstracted features.
- **Decoder (Upsampling)**: A sequence of transposed convolutions to restore spatial resolution. Crucially, it features **skip connections** that concatenate high-resolution feature maps from the encoder with the upsampled features in the decoder. This allows the network to localize structures precisely while maintaining semantic context.

## Dataset
The project uses the **[LGG MRI Segmentation Dataset](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation)** (kaggle_3m). 
- Images consist of 3-channel (RGB) MRI scan slices.
- Masks are binary images where the tumor region is labeled as white (1) and the background as black (0).
- For custom datasets, structure your data such that images and masks (named with a `_mask` suffix) are nested in subject directories inside a main `data/` folder.

## Project Structure
```
.
├── data/                  # Dataset directory
├── models/
│   └── unet.py            # U-Net architecture definition
├── static/                # Flask static assets (uploads/results)
├── templates/             # Flask HTML templates
├── train.py               # Main training script
├── inference.py           # Command-line inference script
├── utils.py               # Data loading, preprocessing, metrics, and losses
├── app.py                 # Lightweight Flask app for web inference
├── requirements.txt       # Project dependencies
└── README.md              # Project documentation
```

## Setup & Installation

1. **Clone the repository** (if applicable) and navigate to the root directory.
2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

## Training Steps
To train the model from scratch, prepare your data directory path and run the `train.py` script. The script manages train/validation splitting, data augmentation, and saves the best model based on validation Dice score.

```bash
python train.py --data_dir data/kaggle_3m --epochs 120 --batch_size 40 --model_save_path models/unet_best.keras
```

Key Highlights:
- Loss function: **Dice Loss** (highly effective for imbalanced segmentation tasks).
- Monitored metrics: IoU (Intersection over Union), Dice Coefficient, and Accuracy.
- Includes data augmentation (Rotation, Shifts, Shearing, Zoom, Flip) to robustly generalize the model.

## Inference

### Command Line
You can test the trained model on a single unseen image:
```bash
python inference.py --model_path models/unet_best.keras --image_path path/to/mri/slice.tif --output_path prediction_mask.png
```

### Web UI (Flask)
A simple Flask server is provided for an interactive web experience:
1. Ensure the model is located at the path specified in `app.py`.
2. Run the application:
   ```bash
   python app.py
   ```
3. Open a browser and navigate to `http://localhost:5000/`. Upload an image and view the segmented output mask.

## Results & Metrics Supported
The training process automatically monitors:
- **IoU (Intersection over Union)**: Measures the overlapping area between the predicted and ground truth masks divided by the union.
- **Dice Coefficient**: Harmonized F1 score that heavily punishes false positives and false negatives, crucial for medical imaging.

*(Note: Model artifacts and sample masks can be stored within the results directory after inference)*
