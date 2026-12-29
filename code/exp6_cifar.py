"""附加实验二：CIFAR-10 上 VGG16 与 DenseNet121 的训练对比与特征可视化。"""

import os
import time

import matplotlib.pyplot as plt
import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import densenet121, vgg16_bn

from common import DATA_DIR, RESULT_DIR, save_json, set_seed

torch.set_num_threads(min(8, torch.get_num_threads()))
set_seed(42)

PARQUET_DIR = os.path.join(DATA_DIR, "cifar_parquet")
CLASSES = ["飞机", "汽车", "鸟", "猫", "鹿", "狗", "青蛙", "马", "船", "卡车"]
MEAN, STD = (0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)
TRAIN_N, TEST_N, EPOCHS, BS = 12000, 3000, 4, 64


class CifarParquet(Dataset):
    """从 HuggingFace 镜像下载的 parquet 文件读取 CIFAR-10。"""

    def __init__(self, path, n=None, transform=None):
        table = pq.read_table(path)
        if n is not None:
            table = table.slice(0, n)
        self.transform = transform
        self.images, self.labels = [], []
        for row in table.to_pylist():
            im = Image.open(__import__("io").BytesIO(row["img"]["bytes"])).convert(
                "RGB"
            )
            self.images.append(np.array(im))  # 32×32×3 uint8
            self.labels.append(int(row["label"]))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        img = Image.fromarray(self.images[i])
        if self.transform:
            img = self.transform(img)
        return img, self.labels[i]


def get_cifar_loaders():
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(MEAN, STD),
        ]
    )
    test_tf = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize(MEAN, STD)]
    )
    tr = CifarParquet(
        os.path.join(PARQUET_DIR, "train-00000-of-00001.parquet"),
        n=TRAIN_N,
        transform=train_tf,
    )
    te = CifarParquet(
        os.path.join(PARQUET_DIR, "test-00000-of-00001.parquet"),
        n=TEST_N,
        transform=test_tf,
    )
    return (
        DataLoader(tr, batch_size=BS, shuffle=True, num_workers=0),
        DataLoader(te, batch_size=BS, shuffle=False, num_workers=0),
        te,
    )


def build_model(name):
    if name == "vgg16":
        model = vgg16_bn(weights=None, num_classes=10)
        # 适配 32×32 输入：全局池化 + 轻量分类头
        model.avgpool = nn.AdaptiveAvgPool2d(1)
        model.classifier = nn.Sequential(
            nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(0.3), nn.Linear(512, 10)
        )
    else:
        model = densenet121(weights=None, num_classes=10)
    return model


def evaluate(model, loader):
    model.eval()
    correct = total = 0
    with torch.no_grad():
        for x, y in loader:
            correct += (model(x).argmax(1) == y).sum().item()
            total += y.numel()
    return correct / total


def train_one(name, trainloader, testloader):
    set_seed(42)
    model = build_model(name)
    opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)
    crit = nn.CrossEntropyLoss()
    hist = {"loss": [], "train_acc": [], "test_acc": [], "time": []}
    print(f"===== {name} =====", flush=True)
    for ep in range(EPOCHS):
        model.train()
        t0 = time.time()
        l_sum, correct, n = 0.0, 0, 0
        for bi, (x, y) in enumerate(trainloader):
            out = model(x)
            loss = crit(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            l_sum += loss.item()
            correct += (out.argmax(1) == y).sum().item()
            n += y.numel()
            if (bi + 1) % 50 == 0:
                print(
                    f"  {name} ep{ep + 1} batch {bi + 1}/{len(trainloader)} "
                    f"loss {l_sum / (bi + 1):.3f}",
                    flush=True,
                )
        acc = evaluate(model, testloader)
        hist["loss"].append(l_sum / len(trainloader))
        hist["train_acc"].append(correct / n)
        hist["test_acc"].append(acc)
        hist["time"].append(time.time() - t0)
        print(
            f"{name} epoch {ep + 1}: loss {hist['loss'][-1]:.4f}, "
            f"train acc {correct / n:.4f}, test acc {acc:.4f}, "
            f"{hist['time'][-1]:.0f}s",
            flush=True,
        )
    torch.save(model.state_dict(), os.path.join(RESULT_DIR, f"cifar_{name}.pt"))
    return model, hist


def get_features(model, name, images):
    model.eval()
    with torch.no_grad():
        feats = model.features(images)
        if name == "densenet121":
            feats = F.relu(feats)
        feats = F.adaptive_avg_pool2d(feats, 1).flatten(1)
    return feats.numpy()


class GradCAM:
    def __init__(self, layer):
        self.acts = None
        self.grads = None
        self.h1 = layer.register_forward_hook(self._forward)

    def _forward(self, module, inp, out):
        self.acts = out
        out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.grads = grad

    def generate(self, x, class_idx=None):
        model = self.model
        out = model(x)
        if class_idx is None:
            class_idx = int(out.argmax(1))
        model.zero_grad()
        out[0, class_idx].backward(retain_graph=True)
        w = self.grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((w * self.acts).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=(32, 32), mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx


def main():
    trainloader, testloader, testset = get_cifar_loaders()
    print("train/test:", len(trainloader.dataset), len(testset), flush=True)

    results = {}
    models = {}
    for name in ["vgg16", "densenet121"]:
        model, hist = train_one(name, trainloader, testloader)
        models[name] = model
        results[name] = {
            "history": hist,
            "final_test_acc": hist["test_acc"][-1],
            "params": int(sum(p.numel() for p in model.parameters())),
            "time_per_epoch": hist["time"],
        }

    # 训练曲线对比
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    colors = {"vgg16": "#d9534f", "densenet121": "#337ab7"}
    epochs = np.arange(1, EPOCHS + 1)
    for name in ["vgg16", "densenet121"]:
        h = results[name]["history"]
        axes[0].plot(epochs, h["loss"], "o-", color=colors[name], label=name.upper())
        axes[1].plot(
            epochs, h["test_acc"], "o-", color=colors[name], label=name.upper()
        )
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("训练损失")
    axes[0].grid(alpha=0.3)
    axes[0].legend()
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Test Accuracy")
    axes[1].set_title("测试准确率")
    axes[1].grid(alpha=0.3)
    axes[1].legend()
    fig.suptitle("CIFAR-10 上 VGG16 与 DenseNet121 的对比")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "fig15_cifar_curves.png"))
    plt.close(fig)

    # t-SNE 特征可视化
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2))
    for ax, name in zip(axes, ["vgg16", "densenet121"]):
        images, labels = [], []
        num = 2000
        for x, y in testloader:
            images.append(x)
            labels.append(y)
            if sum(len(a) for a in labels) >= num:
                break
        images = torch.cat(images)[:num]
        labels = torch.cat(labels)[:num].numpy()
        feats = np.concatenate(
            [get_features(models[name], name, chunk) for chunk in images.split(BS)]
        )
        emb = TSNE(
            n_components=2, perplexity=30, init="pca", random_state=0
        ).fit_transform(feats)
        sc = ax.scatter(emb[:, 0], emb[:, 1], c=labels, cmap="tab10", s=6, alpha=0.8)
        ax.set_title(f"{name.upper()} 特征 t-SNE")
        ax.set_xticks([])
        ax.set_yticks([])
        cbar = fig.colorbar(sc, ax=ax, fraction=0.046, ticks=range(10))
        cbar.ax.set_yticklabels(CLASSES, fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "fig16_cifar_tsne.png"))
    plt.close(fig)

    # Grad-CAM 可视化
    imgs, labels = next(iter(testloader))
    imgs, labels = imgs[:4], labels[:4]
    raw = np.clip(
        np.transpose(imgs.numpy(), (0, 2, 3, 1)) * np.array(STD) + np.array(MEAN), 0, 1
    )
    cam_results = {}
    fig, axes = plt.subplots(3, 4, figsize=(11, 8))
    for j in range(4):
        axes[0, j].imshow(raw[j])
        axes[0, j].set_title(f"真实：{CLASSES[labels[j]]}", fontsize=9)
        axes[0, j].axis("off")
    for row, name in enumerate(["vgg16", "densenet121"], start=1):
        model = models[name]
        with torch.no_grad():
            pred = model(imgs).argmax(1)
        if name == "vgg16":
            pools = [
                i for i, m in enumerate(model.features) if isinstance(m, nn.MaxPool2d)
            ]
            layer = model.features[pools[3] - 1]  # 4×4 分辨率的卷积层输出
        else:
            layer = model.features.denseblock3
        cam_gen = GradCAM(layer)
        cam_gen.model = model
        for j in range(4):
            cam, _ = cam_gen.generate(imgs[j : j + 1], int(pred[j]))
            axes[row, j].imshow(raw[j])
            axes[row, j].imshow(cam, cmap="jet", alpha=0.5)
            axes[row, j].set_title(f"{name} 预测：{CLASSES[pred[j]]}", fontsize=8)
            axes[row, j].axis("off")
        cam_gen.h1.remove()
        cam_results[name] = [float(x) for x in pred.tolist()]
    fig.suptitle("Grad-CAM 可视化（高亮模型关注区域）")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "fig17_cifar_gradcam.png"))
    plt.close(fig)

    results["gradcam_predictions"] = cam_results
    results["train_size"] = TRAIN_N
    results["test_size"] = TEST_N
    results["epochs"] = EPOCHS
    save_json("exp6_cifar.json", results)
    print(
        {
            k: (v.get("final_test_acc") if isinstance(v, dict) else v)
            for k, v in results.items()
        }
    )


if __name__ == "__main__":
    main()
