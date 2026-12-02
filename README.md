# Hard Hat Detection with RT-DETR

This project was made in VS Code to detect workers wearing hard hats and workers without them. The model is RT-DETR, trained from the pretrained `rtdetr-l.pt` weights.

## Dataset

I picked the **Hardhat Computer Vision Dataset** from Roboflow.

- Owner: `new-workspace-1ooxa`
- Task: Object detection
- License: Public Domain
- Dataset URL: https://universe.roboflow.com/new-workspace-1ooxa/hardhat-rnwzx/dataset/1

The labels used by the model are `head` (no hard hat), `helmet` (wearing a hard hat), and `person`.

## Training and results

In VS Code, I opened the project folder, selected its Python environment, and ran these commands in the terminal:

```text
python train_rtdetr.py
python test_rtdetr.py
python live_rtdetr.py
```

The Roboflow dataset has 5,000 images at 416 x 416 pixels. My laptop could not manage training on all the images at that size, so I used about 525 images (15% of the training data), resized them to 320 x 320, used a batch size of 4, froze 20 layers, and trained for 5 epochs. This kept the workload manageable, but the smaller dataset and short training may have limited the results.

The saved training settings show patience was left at its default value of 100; it was not reduced. The run was limited to 5 epochs. The best weights were saved at `runs/detect/train-6/weights/best.pt`. These results are an early test, not a final accuracy guarantee.

These are validation mAP50, precision, and recall scores (not a general measure of accuracy).

Class	  mAP50	Precision	Recall
Head	  0.794	77.8%	      76.8%
Helmet  0.802	83.9%	      76.0%
Person  0.015	N/A	      N/A

The `person` score is low because only 26 of 1,000 validation images had a separate `person` label. The `head` and `helmet` labels were much more common, so the test scripts count those two classes to estimate the total number of people.

I ran `test_rtdetr.py` on the test images. It saves marked-up images in `runs/detect/predict`; the example below shows one result.

One test image reported 14 people, all wearing hard hats.

![Prediction on a test image](docs/images/test-prediction.jpg)

I also tried the model with my laptop camera using `live_rtdetr.py`. In this example it detected one head without a hard hat.

![Laptop camera test](docs/images/live-test.png)

## Mechanism: How C Executable works

C language does not have built-in tools to train heavy AI models on its own. So, instead of making separate Python files, I used one single C file (`hardhat_rtdetr.c`) that handles everything in two simple parts:

*1. Running the AI Tool from C:* When we turn `hardhat_rtdetr.c` into an `.exe` program and run it, the C code first creates the `data.yaml` settings file on its own.

*2. Reading Results and Counting in C:* While testing the images, the AI saves what it found for each photo into a simple text file (`.txt`) using numbers (`0` for head without a hard hat, and `1` for helmet)

# STEPS:

*1. Create `data.yaml`:* C writes the dataset folders and class names so RT-DETR can find the images and labels.

*2. Train and validate:* C starts Python with the RT-DETR API. It trains for 5 epochs using 15% of the training data, batch size 4, and 20 frozen layers to reduce the work on my laptop. It then prints the validation mAP scores.

*3. Run predictions:* The program loads the trained weights and checks the test images. It saves marked images and `.txt` detection files in `runs/detect/c_predict`.

*4. Count detections:* C reads the text files. Class `0` means no hard hat and class `1` means wearing a hard hat. It adds these counts and prints the total for each image.

*5. Compile and run:* From the project folder, compile the C file and run the executable:

   ```text
   gcc hardhat_rtdetr.c -o hardhat_rtdetr.exe
   .\hardhat_rtdetr.exe
   ```

If training or prediction fails, the program shows an error and stops. It pauses at the end so I can read the results.
