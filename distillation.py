import gc, os
from datetime import datetime

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as tv_models
import torchvision.transforms as T
from tqdm import tqdm
from transformers import AutoImageProcessor, AutoModel

from kd_vit2cnn.dataloaders import CustomDataLoader
from kd_vit2cnn.datasets import SimpleImageDataset
from kd_vit2cnn.helpers import EarlyStopping
from kd_vit2cnn.modules import CNNWithFeatureProjector
from kd_vit2cnn.utils import get_image_files, random_split

torch.backends.cudnn.benchmark = True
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

def distillation_step():
    start_time = datetime.now()

    # The teacher model, a ViT
    teacher_model, teacher_processor = \
        get_hf_model("facebook/dinov3-vith16plus-pretrain-lvd1689m", freeze=True)
    teacher_model = teacher_model.to(device)
    teacher_emb_dim = 1280

    # The student model, a CNN
    student_model, student_transforms = \
        get_tv_model("mobilenet_v3_large", tv_models.MobileNet_V3_Large_Weights.DEFAULT)
    student_transforms = T.Compose([
        T.ToTensor(),
        student_transforms
    ])
    student_feature_ch = 960    # Last layer output channel, note: MobileNetV3 Small: 576, Large: 960

    patch_size = 16     # Patch size of ViT
    image_size = 224    # Input image size of CNN
    target_spatial_size = int(image_size / patch_size)
    target_spatial_size = (target_spatial_size, target_spatial_size)

    # Connect student network's backbone to feature projector
    student_model = \
        CNNWithFeatureProjector(
            student_model.features,
            student_feature_ch,
            teacher_emb_dim,
            target_spatial_size,
            resize_mode="bicubic",
            use_layernorm=True,
            use_pos_embed=False
            )
    student_model = student_model.to(device)

    image_files = get_image_files("images/mixed")
    train_images, val_images = random_split(image_files, ratio=0.8, seed=42)
    print(f"Total: {len(image_files)}, Train: {len(train_images)}, Val: {len(val_images)}")

    train_dataset = SimpleImageDataset(images=train_images)
    val_dataset = SimpleImageDataset(images=val_images)

    train_dataloader = CustomDataLoader(
        dataset=train_dataset,
        processor=teacher_processor,
        transforms=student_transforms,
        transforms_v1=True,
        batch_size=32,
        shuffle=False
    )

    val_dataloader = CustomDataLoader(
        dataset=val_dataset,
        processor=teacher_processor,
        transforms=student_transforms,
        transforms_v1=True,
        batch_size=32,
        shuffle=False
    )

    optimizer = torch.optim.AdamW(student_model.parameters(), lr=1e-3)
    lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer=optimizer,
        mode="min",
        factor=0.1,
        patience=5,
        threshold=0.01,
        threshold_mode="rel",
        cooldown=1,
        min_lr=1e-6,
    )
    earlystopping = EarlyStopping(patience=10, min_delta=0.005, mode="min")

    total_epochs = 50
    grad_accum_batch = 1

    train_losses = []
    val_losses = []
    earlystopped = None
    for epoch_i in range(total_epochs):
        if earlystopped:
            print("Early stopped.")
            break

        for phase in ("train", "val"):
            if phase == "train":
                dataloader = train_dataloader
                student_model.train()
                optimizer.zero_grad() # Reset gradient at each epoch
            else:
                dataloader = val_dataloader
                student_model.eval()

            epoch_losses = []
            batch_cnt = 0
            with tqdm(dataloader, desc=f"Epoch {epoch_i+1}/{total_epochs} - {phase}", ascii=True) as pbar:
                for batch_idx, (teacher_inputs, student_inputs) in enumerate(pbar):
                    batch_cnt += 1

                    # Get teacher model's output
                    with torch.no_grad():
                        teacher_inputs = teacher_inputs.to(teacher_model.device)
                        teacher_outputs = teacher_model(**teacher_inputs)
                        teacher_outputs = teacher_outputs.last_hidden_state[:, 1:] # Take only the patch token
                        teacher_outputs = F.adaptive_avg_pool1d(
                            teacher_outputs.transpose(1, 2),
                            output_size=int(target_spatial_size[0] * target_spatial_size[1])
                        ).transpose(1, 2) # Pooling across token dimension

                    # Get student model's output (after projection)
                    with torch.set_grad_enabled(phase == "train"):
                        if isinstance(student_inputs, (list, np.ndarray)):
                            student_inputs = torch.stack(student_inputs)
                        student_inputs = student_inputs.to(student_model.device)
                        student_outputs = student_model(student_inputs)

                        cosine_similarity = F.cosine_similarity(teacher_outputs, student_outputs)
                        loss_cos = (1 - cosine_similarity).mean()
                        loss_mse = F.mse_loss(teacher_outputs, student_outputs)
                        loss = loss_cos + 0.1 * loss_mse
                        epoch_losses.append(loss.item())

                    if phase == "train":
                        loss.backward()

                        if (batch_cnt >= grad_accum_batch) or (batch_idx == len(train_dataloader) - 1):
                            optimizer.step()
                            batch_cnt = 0
                            optimizer.zero_grad()

            epoch_loss = np.array(epoch_losses).mean().item()

            if phase == "train":
                train_losses.append(epoch_loss)
            else:
                val_losses.append(epoch_loss)
                lr_scheduler.step(epoch_loss)
                earlystopped = earlystopping.check(epoch_loss)
                improving = not earlystopping.is_stagnant
                if earlystopped or improving:
                    # Save checkpoint
                    checkpoint = {
                        "epoch"         : epoch_i,
                        "model"         : student_model.state_dict(),
                        "optimizer"     : optimizer.state_dict(),
                        "lr_scheduler"  : lr_scheduler.state_dict(),
                        "earlystopping" : earlystopping.state_dict(),
                        "train_losses"  : train_losses,
                        "val_losses"    : val_losses,
                    }
                    checkpoint_path = \
                        f"checkpoints/distillation/{start_time.strftime('%Y-%m-%d')}/{start_time.strftime('%H-%M-%S')}/epoch-{epoch_i+1}.pt"
                    os.makedirs(os.path.dirname(checkpoint_path), exist_ok=True)
                    torch.save(checkpoint, checkpoint_path)

            torch.cuda.empty_cache()
            gc.collect()

        print(f"Train loss: {train_losses[epoch_i]:.4f}, val loss: {val_losses[epoch_i]:.4f}")

    # Visualize losses
    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    distillation_step()