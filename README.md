# Computer vision experiments

What changes when the output is a label, a box or a mask? These notebooks explore all three with YOLOv8, alongside exercises in training classifiers and using a CNN to extract features.

## First run without image downloads

Start with [KNN](Practical%20tasks/KNN.ipynb). It uses the breast cancer dataset bundled with scikit-learn. Run the cells in order and look for a confusion matrix and a classification report. This is a tabular baseline, so you can check the environment before setting up the image experiments.

From the repository root, use Python 3 in a fresh virtual environment. Activate it with the command for your shell.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install jupyterlab scikit-learn
python -m jupyter lab
```

In Windows PowerShell, use `.\.venv\Scripts\Activate.ps1` instead of `source`. The notebooks don’t pin a shared environment.

KNN fits a scaler on the training split and applies it to the held-out rows. Compare its three-neighbor vote with [a linear SVM](Practical%20tasks/SVM.ipynb) using the same split. The [dense network](Practical%20tasks/ANN.ipynb) adds TensorFlow, NumPy and pandas.

## Pick a vision task

Install `ultralytics`, `matplotlib` and `opencv-python` in the notebook environment. Replace the absolute paths in the cells with your own media and matching weights. Several cells open desktop windows with `cv2.imshow` or `show=True`.

| Question | Notebook and inputs | What to inspect |
| --- | --- | --- |
| What’s in the image? | [Classification](Classification/yolo_classification2.ipynb) · `yolov8n-cls.pt` and a photo | Class probabilities and a plotted prediction. Later cells process a video into `output_video.mp4`. |
| How does training change the classifier? | [Fine-tuning](Classification/yolo_classification.ipynb) · class folders for the Alzheimer’s image dataset | Five training epochs, validation and a single-image prediction. Supply your own authorized dataset and splits. |
| Where are the objects? | [Image](Detection/YOLO_Detection.ipynb) or [video](Detection/YOLO_Detection2.ipynb) · `yolov8n.pt` | Boxes at a confidence threshold of 0.4. The video version streams results frame by frame. |
| Which pixels belong to each object? | [Segmentation](Segmentation/YOLO_Segmentation.ipynb) · `yolov8n-seg.pt`, an image and a clip | Plotted masks and an annotated video. Set a writable output path first. |

## From images to feature vectors

[The CNN training exercise](Practical%20tasks/sec1%5B1%5D.ipynb) reads labeled `train` and `test` directories and saves a Keras model. Use TensorFlow, Keras, NumPy, Pillow, scikit-learn and joblib for these experiments. Match folder names across splits and check the paths in each notebook.

In [CNN + logistic regression](Practical%20tasks/CNN_LR_code.ipynb), the image generators use `shuffle=False` so extracted rows line up with labels. Look at which model receives `fit`. The script runs the CNN’s `predict` before fitting the logistic classifier, without first training that extractor.

Other classifiers in the same folder include [a decision tree](Practical%20tasks/CNN_DT_code.ipynb), [naive Bayes](Practical%20tasks/CNN_NB_code.ipynb), [KNN](Practical%20tasks/cnn-knn-code.ipynb), [SVM](Practical%20tasks/cnn-svm-code.ipynb) and [AdaBoost](Practical%20tasks/CNN_adaboost_code.ipynb). The [CatBoost](Practical%20tasks/CNN_CatBoost_code.ipynb), [LightGBM](Practical%20tasks/CNN_LightGBM_code.ipynb) and [XGBoost](Practical%20tasks/CNN_XGBoost_code.ipynb) variants need their respective packages.

The image datasets, videos and YOLO weights are external. Use new output paths and regenerate local models when repeating an experiment.
