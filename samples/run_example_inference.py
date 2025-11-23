import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Ensure project root is on the path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from mrcnn import model as modellib
from mrcnn import config as mrcnn_config
from mrcnn import visualize


class InferenceConfig(mrcnn_config.Config):
    NAME = "inference_example"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    IMAGE_MIN_DIM = 256
    IMAGE_MAX_DIM = 256
    # For COCO we have 80 classes + background
    NUM_CLASSES = 1 + 80
    # Reduce detection threshold for demonstration
    DETECTION_MIN_CONFIDENCE = 0.0


def main():
    config = InferenceConfig()
    model_dir = os.path.join(ROOT_DIR, "logs")
    print("Building Mask R-CNN model in inference mode...")
    model = modellib.MaskRCNN(mode="inference", config=config, model_dir=model_dir)
    print("Model object created.")

    # Weights file shipped with the samples folder
    weights_path = os.path.join(ROOT_DIR, "samples", "mask_rcnn_coco.h5")
    if not os.path.exists(weights_path):
        print("Weights file not found:", weights_path)
        return
    print("Loading weights from:", weights_path)
    model.load_weights(weights_path, by_name=True)

    # Sample image
    image_path = os.path.join(ROOT_DIR, "images", "sample.jpg")
    if not os.path.exists(image_path):
        print("Sample image not found:", image_path)
        return

    # Read image
    try:
        from skimage.io import imread
        image = imread(image_path)
    except Exception:
        # Fallback to PIL
        from PIL import Image
        image = np.array(Image.open(image_path).convert('RGB'))

    # Run detection
    print("Running detection on:", image_path)
    results = model.detect([image], verbose=1)
    r = results[0]

    n_instances = r.get('rois', np.array([])).shape[0]
    print(f"Detected {n_instances} instances")
    print("Class IDs:", r.get('class_ids'))
    print("Scores:", r.get('scores'))

    # Visualize and save result
    out_path = os.path.join(ROOT_DIR, "samples", "detection_result.png")
    print("Saving visualization to:", out_path)
    # Create simple COCO class name placeholders so display_instances can label
    class_names = ['BG'] + [f'class{i}' for i in range(1, 81)]
    fig, ax = plt.subplots(1, figsize=(12, 12))
    visualize.display_instances(image, r['rois'], r['masks'], r['class_ids'],
                                class_names,
                                scores=r.get('scores'), ax=ax)
    fig.savefig(out_path)
    plt.close(fig)
    print("Done.")


if __name__ == '__main__':
    main()
