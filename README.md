## Model Background 
YOLOv26 is use which classifies the objects in the image and gives the bounding box coordinates of the detected objects. 
The model is trained on the COCO dataset which contains 80 classes of objects. The model is used to detect the landmarks
in the image and give the bounding box coordinates of the detected landmarks. The model is also used to classify the detected landmarks into one of the 80 classes of objects. The model is used to track the detected landmarks in the video and give the bounding box coordinates of the tracked landmarks. The model is also used to classify the tracked landmarks into one of the 80 classes of objects. The model is used to detect the landmarks in the image and give the bounding box coordinates of the detected landmarks. The model is also used to classify the detected landmarks into one of the 80 classes of objects. The model is used to track the detected landmarks in the video and give the bounding box coordinates of the tracked landmarks. 
The model is also used to classify the tracked landmarks into one of the    

Architecture is as shown below 
<p align="left">
  <img src="./images/architecture.png" width="50%" height="50%" />
</p>

Classifies 80 Objects as shown below 

| ID | Class | ID | Class | ID | Class |
|----|-------|----|-------|----|-------|
| 0 | person | 28 | suitcase | 56 | chair |
| 1 | bicycle | 29 | frisbee | 57 | couch |
| 2 | car | 30 | skis | 58 | potted plant |
| 3 | motorcycle | 31 | snowboard | 59 | bed |
| 4 | airplane | 32 | sports ball | 60 | dining table |
| 5 | bus | 33 | kite | 61 | toilet |
| 6 | train | 34 | baseball bat | 62 | tv |
| 7 | truck | 35 | baseball glove | 63 | laptop |
| 8 | boat | 36 | skateboard | 64 | mouse |
| 9 | traffic light | 37 | surfboard | 65 | remote |
| 10 | fire hydrant | 38 | tennis racket | 66 | keyboard |
| 11 | stop sign | 39 | bottle | 67 | cell phone |
| 12 | parking meter | 40 | wine glass | 68 | microwave |
| 13 | bench | 41 | cup | 69 | oven |
| 14 | bird | 42 | fork | 70 | toaster |
| 15 | cat | 43 | knife | 71 | sink |
| 16 | dog | 44 | spoon | 72 | refrigerator |
| 17 | horse | 45 | bowl | 73 | book |
| 18 | sheep | 46 | banana | 74 | clock |
| 19 | cow | 47 | apple | 75 | vase |
| 20 | elephant | 48 | sandwich | 76 | scissors |
| 21 | bear | 49 | orange | 77 | teddy bear |
| 22 | zebra | 50 | broccoli | 78 | hair drier |
| 23 | giraffe | 51 | carrot | 79 | toothbrush |
| 24 | backpack | 52 | hot dog | | |
| 25 | umbrella | 53 | pizza | | |
| 26 | handbag | 54 | donut | | |
| 27 | tie | 55 | cake | | |

## Goal
Goal of this project is to detect only few objects from webcam of laptop. 
The detected objects are then classified into one of the 80 classes of objects. The detected objects are then tracked 
in the video and give the bounding box with attribute showing detected class name. 

Selected classes to detect for this project is person, cup, apple, chair, laptop, cell phone, book.

## Installation

Follow the steps below to set up the environment using the provided `environment.yml` file.

**Prerequisites:** 
- Make sure you have [Anaconda](https://www.anaconda.com/download) or [Miniconda](https://docs.conda.io/en/latest/miniconda.html) installed.
- Python **3.12** or higher
1. Clone the repository:
    ```bash
    git clone <your-repo-url>
    cd yolo_webcam
    ```

2. Create the conda environment from `environment.yml`:
    ```bash
    conda env create -f environment.yml
    ```

3. Activate the environment:
    ```bash
    conda activate yolo_webcam
    ```

4. Run the application:
    ```bash
    python streamlit run app.py
    ```

---

## Expected Results

The model detects and tracks the selected classes — **person, cup, apple, chair, laptop, cell phone, book** — in real time from the webcam feed. Each detected object is highlighted with a bounding box and labelled with its class name.

A sample output is shown below:

<p align="center">
  <img src="./images/result-1.png" width="75%" height="75%" />
</p>