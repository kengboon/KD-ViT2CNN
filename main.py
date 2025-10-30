import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
import torchvision.models as tv_models
import torchvision.transforms as T
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from kd_vit2cnn.datasets import SimpleImageDataset
from kd_vit2cnn.modules import CNNWithFeatureProjector

device = "cuda" if torch.cuda.is_available() else "cpu"

def get_hf_model(model_id: str, freeze: bool=False):
    processor = AutoImageProcessor.from_pretrained(model_id)
    model: nn.Module = AutoModel.from_pretrained(model_id)
    if freeze:
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
    return model, processor

def get_tv_model(model_name: str, weights: tv_models.WeightsEnum, freeze: bool=False):
    model: nn.Module = getattr(tv_models, model_name)(weights=weights)
    transforms = weights.transforms()
    if freeze:
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
    return model, transforms

def main():
    # The teacher model, a ViT
    teacher_model, teacher_processor = \
        get_hf_model("facebook/dinov3-vith16plus-pretrain-lvd1689m", freeze=True)
    teacher_model = teacher_model.to(device)
    teacher_emb_dim = 1280

    # The student model, a CNN
    student_model, student_transforms = \
        get_tv_model("mobilenet_v3_large", tv_models.MobileNet_V3_Large_Weights.DEFAULT)
    student_feature_ch = 960    # Last layer output channel, note: MobileNetv3_small: 576, large: 960

    patch_size = 16     # Patch size of ViT
    image_size = 224    # Input image size of CNN
    target_spatial_size = int(image_size / patch_size)
    target_spatial_size = (target_spatial_size, target_spatial_size)

    # Connect student network's backbone to feature projector
    student_model = \
        CNNWithFeatureProjector(student_model.features, student_feature_ch, teacher_emb_dim, target_spatial_size)
    student_model = student_model.to(device)

    train_dataset = SimpleImageDataset("images/train-0/all")
    val_dataset = SimpleImageDataset("images/train-0/all")

    optimizer = torch.optim.Adam(student_model.parameters(), lr=1e-3)

    all_losses = []
    for _ in tqdm(range(10), ascii=True):
        optimizer.zero_grad() # Reset gradient at each epoch
        i_losses = []
        for image_idx, image in enumerate(train_dataset):
            # Get teacher model's output
            with torch.no_grad():
                teacher_inputs = teacher_processor(images=[image], return_tensors="pt").to(teacher_model.device)
                teacher_outputs = teacher_model(**teacher_inputs)
                teacher_outputs = teacher_outputs.last_hidden_state[:, 5:] # Take only the patch token

            # Get student model's output (after projection)
            image = T.ToTensor()(image)
            student_input = student_transforms(image).unsqueeze(0).to(student_model.device)
            student_output = student_model(student_input)

            loss = F.cosine_similarity(teacher_outputs, student_output)
            loss = (1 - loss).mean()
            loss.backward()

            if image_idx == len(train_dataset) - 1:
                optimizer.step()

            i_losses.append(loss.item())
        all_losses.append(np.array(i_losses).mean())
    print(all_losses)

if __name__ == "__main__":
    main()