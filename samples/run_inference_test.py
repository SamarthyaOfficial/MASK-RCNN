import os
import sys

# Ensure project root is on the path
ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT_DIR)

from mrcnn import model as modellib
from mrcnn import config as mrcnn_config

class InferenceConfig(mrcnn_config.Config):
    NAME = "inference_test"
    GPU_COUNT = 1
    IMAGES_PER_GPU = 1
    # Keep image sizes small for a quick build
    IMAGE_MIN_DIM = 256
    IMAGE_MAX_DIM = 256


if __name__ == '__main__':
    try:
        config = InferenceConfig()
        model_dir = os.path.join(ROOT_DIR, "logs")
        print("Building Mask R-CNN model in inference mode...")
        model = modellib.MaskRCNN(mode="inference", config=config, model_dir=model_dir)
        print("Model built successfully.")
        if hasattr(model, 'keras_model') and model.keras_model is not None:
            print("Keras model type:", type(model.keras_model))
            try:
                model.keras_model.summary()
            except Exception as ex:
                print("Could not print full summary:", ex)
        else:
            print("No Keras model available on the MaskRCNN object.")
    except Exception as e:
        print("Error while building model:", e)
        raise
