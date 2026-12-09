import argparse
import copy
import time
import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import transforms

from datasets import FER2013
from models import build_model


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_root", default="./fer2013.csv", type=str, help="path to dataset")
    ap.add_argument("--model_name", default="ResNet18", type=str, help="ResNet18 or VGG19")
    ap.add_argument("--bs", default=64, type=int, help="batch size")
    ap.add_argument("--num_workers", default=0, type=int, help="number of workers")
    ap.add_argument("--lr", default=5e-4, type=float, help="initial learning rate")
    ap.add_argument("--epochs", default=8, type=int, help="number of epochs")
    ap.add_argument("--save_path", default="best_resnet18.pth", type=str, help="path to save best weights")
    ap.add_argument("--no_pretrained", action="store_true", help="disable pretrained weights")
    return ap.parse_args()


def train_and_eval(model, dataloaders, lengths, criterion, optimizer, scheduler, epochs, save_path):
    since = time.time()
    best_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(epochs):
        epoch_start = time.time()
        print(f"Epoch {epoch + 1}/{epochs}")
        print("-" * 20)

        for phase in ["train", "val"]:
            if phase == "train":
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for i, (inputs, labels) in enumerate(dataloaders[phase]):
                batch_size = inputs.size(0)
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == "train"):
                    outputs = model(inputs)
                    loss = criterion(outputs, labels)
                    _, preds = torch.max(outputs, 1)

                    if phase == "train":
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * batch_size
                running_corrects += torch.sum(preds == labels.data).item()

                if phase == "train" and (i + 1) % 100 == 0:
                    print(f"  진행 중: {i + 1}/{len(dataloaders[phase])} 배치")

            if phase == "train" and scheduler is not None:
                scheduler.step()

            epoch_loss = running_loss / lengths[phase]
            epoch_acc = running_corrects / lengths[phase]
            print(f"{phase} Loss: {epoch_loss:.4f} | Acc: {epoch_acc:.4f}")

            if phase == "val" and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_wts = copy.deepcopy(model.state_dict())
                torch.save({
                    "epoch": epoch + 1,
                    "model_state_dict": best_wts,
                    "best_acc": best_acc,
                }, save_path)
                print(f"  -> 최고 검증 정확도 갱신! ({best_acc:.4f}) 저장 완료: {save_path}")

        epoch_time = time.time() - epoch_start
        print(f"Epoch {epoch + 1} 소요 시간: {int(epoch_time // 60)}분 {int(epoch_time % 60)}초\n")

    elapsed = time.time() - since
    print(f"학습 완료! 총 소요 시간: {int(elapsed // 60)}분 {int(elapsed % 60)}초")
    print(f"최고 검증 정확도(Best Val Acc): {best_acc:.4f}")

    model.load_state_dict(best_wts)
    return model


def main():
    args = get_args()
    print(f"사용 디바이스: {device} | 모델: {args.model_name} | 에포크: {args.epochs}")

    crop_size = 44

    # 표정 변화(회전, 좌우반전, 자르기)와 픽셀 정규화 적용
    transform_train = transforms.Compose([
        transforms.RandomRotation(10),
        transforms.RandomCrop(crop_size),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    # 학습 중 빠른 검증을 위해 단일 CenterCrop 사용
    transform_val = transforms.Compose([
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    train_dataset = FER2013(args.dataset_root, split="TRAIN", transform=transform_train)
    val_dataset = FER2013(args.dataset_root, split="PUBLIC_TEST", transform=transform_val)

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.bs,
        shuffle=True,
        num_workers=args.num_workers,
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.bs,
        shuffle=False,
        num_workers=args.num_workers,
    )

    dataloaders = {"train": train_loader, "val": val_loader}
    lengths = {"train": len(train_dataset), "val": len(val_dataset)}

    model = build_model(args.model_name, pretrained=not args.no_pretrained).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)

    train_and_eval(
        model=model,
        dataloaders=dataloaders,
        lengths=lengths,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        epochs=args.epochs,
        save_path=args.save_path,
    )


if __name__ == "__main__":
    main()