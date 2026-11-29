#include <stdio.h>   
#include <stdlib.h>  
#include <string.h>  

int main() {
    FILE *fp;

    // Step 1: Create data.yaml so RT-DETR knows the dataset paths and class names
    printf("Step 1: Creating data.yaml...\n");
    fp = fopen("data.yaml", "w");
    if (fp == NULL) {
        printf("Error: Could not create data.yaml\n");
        return 1;
    }
    fprintf(fp, "path: ./coco_dataset\n");
    fprintf(fp, "train: images/train\n");
    fprintf(fp, "val: images/valid\n");
    fprintf(fp, "test: images/test\n");
    fprintf(fp, "names:\n");
    fprintf(fp, "  0: head\n");
    fprintf(fp, "  1: helmet\n");
    fprintf(fp, "  2: person\n");
    fclose(fp);

    // Step 2: Train and validate RT-DETR (using 15% images, batch=4, freeze=20 for laptop CPU)
    // Python is needed because Ultralytics provides RT-DETR training through its Python API.
    printf("Step 2: Training and validating RT-DETR...\n");
    int train_status = system(
        "venv\\Scripts\\python.exe -c \"from ultralytics import RTDETR; "
        "model=RTDETR('rtdetr-l.pt'); "
        "model.train(data='data.yaml', epochs=5, imgsz=320, fraction=0.15, "
        "batch=4, freeze=20, amp=False, project='runs/detect', "
        "name='c_model', exist_ok=True); "
        "metrics=model.val(); "
        "print(f'mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}')\""
    );
    if (train_status != 0) {
        printf("Training failed or stopped.\n");
        return 1;
    }

    // Step 3: Run RT-DETR predictions on test images and save label .txt files (save_txt=True)
    printf("Step 3: Running predictions on test images...\n");
    int pred_status = system(
        "venv\\Scripts\\python.exe -c \"from ultralytics import RTDETR; "
        "model=RTDETR('runs/detect/c_model/weights/best.pt'); "
        "model.predict(source='coco_dataset/images/test', conf=0.4, "
        "save=True, save_txt=True, project='runs/detect', "
        "name='c_predict', exist_ok=True)\""
    );
    if (pred_status != 0) {
        printf("Prediction encountered an error.\n");
        return 1;
    }

    // Step 4: Native C Counter - Read the saved label files and count people with and without hard hats
    printf("\nStep 4: Counting people with and without hard hats in C...\n");
    system("dir /b runs\\detect\\c_predict\\labels\\*.txt > label_list.txt");

    FILE *list_fp = fopen("label_list.txt", "r");
    if (list_fp == NULL) {
        printf("No detection label files found.\n");
        return 1;
    }

    char filename[256];
    char filepath[512];

    // Loop through every predicted label file
    while (fgets(filename, sizeof(filename), list_fp)) {
        // Remove newline character at the end of filename
        filename[strcspn(filename, "\r\n")] = 0;

        snprintf(filepath, sizeof(filepath), "runs\\detect\\c_predict\\labels\\%s", filename);
        FILE *lbl_fp = fopen(filepath, "r");
        if (lbl_fp == NULL) continue;

        // C counter variables for the current image
        int no_hardhat = 0;
        int hardhat = 0;
        int class_id;
        float x, y, w, h;

        // Read each detected object line: class_id x y w h
        while (fscanf(lbl_fp, "%d %f %f %f %f", &class_id, &x, &y, &w, &h) == 5) {
            if (class_id == 0) {
                no_hardhat++; // Class 0: head (not wearing hard hat)
            } else if (class_id == 1) {
                hardhat++;    // Class 1: helmet (wearing hard hat)
            }
        }
        fclose(lbl_fp);

        int total_persons = no_hardhat + hardhat;
        printf("%s -> Total Persons: %d | Wearing Hard Hat: %d | Not Wearing Hard Hat: %d\n",
               filename, total_persons, hardhat, no_hardhat);
    }
    fclose(list_fp);

    printf("\nDone! Boxed images saved in runs\\detect\\c_predict\n");
    system("pause");
    return 0;
}
