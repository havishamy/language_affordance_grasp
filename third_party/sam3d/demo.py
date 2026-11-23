import sys

# import inference code
sys.path.append("notebook")
from notebook.inference import Inference, load_image, load_single_mask

# load model
tag = "hf"
config_path = f"checkpoints/{tag}/pipeline.yaml"
inference = Inference(config_path, compile=False)

# load image (RGBA only, mask is embedded in the alpha channel)
image = load_image("/home/dsj/code/sam-3d-objects/notebook/images/3neck/image.png")
mask = load_single_mask("/home/dsj/code/sam-3d-objects/notebook/images/3neck")

# run model
output = inference(image, mask, seed=42)

# export gaussian splat
output["gs"].save_ply(f"splat1.ply")
print("Your reconstruction has been saved to splat1.ply")
