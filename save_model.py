
#11 saving and loading the data

from pathlib import Path
model_0

#11 a , creating models dict

MODEL_PATH = Path("model")
MODEL_PATH.mkdir(parents=True, exist_ok = True)

#11 b, save model path
MODEL_NAME = ("01_model_workflow.pth")
SAVE_MODEL_PATH = MODEL_PATH / MODEL_NAME

#11 c , actually saved model
torch.save(obj=model_0.state_dict(),f=SAVE_MODEL_PATH)
