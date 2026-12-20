# Tiny Machine Learning Models for Maize Disease Identification

This project compares five small neural networks that identify maize leaf diseases from photos. The aim is to find models accurate enough to be useful and small enough for low-cost devices.

![Sample leaves from each class](images/leaves.png)

The models recognise five classes: blight, common rust, gray leaf spot, streak virus and healthy leaves.

## Results

| Model | Size | Accuracy, all 5 classes | Accuracy, 4 published classes | Same, without near copies |
| --- | ---: | ---: | ---: | ---: |
| MobileNet | 13.0 MB | 98.5% | 99.3% | 99.0% |
| Custom CNN (`dnn`) | 1.3 MB | 96.4% | 97.3% | 96.1% |
| SqueezeNet-style | 485 KB | 96.3% | 96.9% | 96.6% |
| ShuffleNet-style | 85 KB | 93.4% | 93.0% | 89.5% |
| EfficientNetB0 | 16.3 MB | 22.3% | 24.1% | 26.3% |

- **All 5 classes:** recorded in the training notebooks, on 3,954 validation images.
- **4 published classes:** measured again with `evaluate.py` on the saved models and the 3,134 validation images in this repository.
- **Without near copies:** the same test on the 1,859 images with no close match in the training set.

MobileNet is the most accurate. SqueezeNet-style gives the best balance, at about 27 times smaller for around 2 points less accuracy.

EfficientNetB0 reached 99% on training images but failed on validation images. A likely cause is that images were scaled to 0–1, while the Keras version expects 0–255. This has not been retested.

## Limitations

- **Copies in the dataset:** it includes repeated and augmented versions of the same photos, and these were split by file name instead of by leaf. At least 1,275 of the 3,134 published validation images closely match a training image, including nearly all blight images. Accuracy on new photos is likely to be lower, and blight accuracy cannot be judged from this split.
- **No separate test set:** the notebooks call their final score "test accuracy", but it uses the validation images.
- **Missing class:** the streak virus images are not in this repository, so the five-class training cannot be repeated from it alone.
- **Simplified models:** the ShuffleNet and SqueezeNet models follow the ideas of those designs but are not exact copies. The ShuffleNet version has no channel shuffle.
- **Not tested on a device here:** this repository does not include microcontroller measurements.

## Reproduce the accuracy check

You need Python 3.12.

```bash
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python evaluate.py
```

To check selected models only, add their names: `python evaluate.py mobilenet dnn`.

The full download is about 320 MB because it includes the images. To get only the code and models:

```bash
git clone --filter=blob:none --sparse https://github.com/Fortune-Labs/Comparative_Analysis_of_Tiny_Machine-Learning_Models_for_Maize_Crop_Disease_Identification.git
cd Comparative_Analysis_of_Tiny_Machine-Learning_Models_for_Maize_Crop_Disease_Identification
git sparse-checkout set images models
```

## Training

All models used 96 × 96 colour images, 20 epochs, a batch size of 32, the Adam optimizer and an 80/20 training and validation split. MobileNet and EfficientNetB0 started from ImageNet weights. The notebooks in `models/` need TensorFlow 2, OpenCV, pandas, seaborn, matplotlib and scikit-learn, which are not in `requirements.txt`.

The confusion matrix, classification report and ROC outputs were removed from the notebooks. The validation images had been shuffled, so predictions were compared with the wrong labels. The code is now fixed, and running the notebooks will create correct versions.

## Dataset

| Class | Images in this repository |
| --- | ---: |
| Blight | 4,099 |
| Common rust | 3,480 |
| Gray leaf spot | 4,152 |
| Healthy | 3,948 |
| Streak virus | Not included |

The images were combined from public sources, and augmented versions were added:

- N. Mduma et al. [The Nelson Mandela African Institution of Science and Technology Maize dataset](https://doi.org/10.7910/DVN/GDON8Q). Harvard Dataverse, 2022. CC0 1.0.
- P. K. Mensah et al. [Dataset for Crop Pest and Disease Detection](https://doi.org/10.17632/bwh3zbpkpv.1). Mendeley Data, 2023. CC BY 4.0.
- Images from Kaggle. The exact Kaggle dataset is not recorded in the paper.

Please credit the original sources if you reuse these images.

## Publication

F. A. Wulnye, E. A. E. Arthur, D. A. N. Gookyi. "[Comparative analysis of tiny machine learning models for maize crop disease identification](https://csirjasit.org/index.php/journal/article/view/2)." *Journal of Applied Science and Information Technology*, 2024.

The accuracies in the first column of the results table match Table 3 of the paper. The paper's abstract gives different figures, such as 97.32% for MobileNet, which the saved notebooks do not reproduce.
