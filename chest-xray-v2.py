import marimo

__generated_with = "0.25.2"
app = marimo.App()


@app.cell
def _():
    #1. Imports
    import torch
    import torch.nn as nn
    from pathlib import Path
    import matplotlib.pyplot as plt
    import numpy as np
    import re

    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve
    from sklearn.model_selection import train_test_split, StratifiedGroupKFold
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms
    from torchvision.models import resnet18, ResNet18_Weights

    DATA_DIR = Path(
        r"C:\Users\jholl\.cache\kagglehub\datasets\paultimothymooney"
        r"\chest-xray-pneumonia\versions\2\chest_xray"
    )
    return (
        ConfusionMatrixDisplay,
        DATA_DIR,
        DataLoader,
        Path,
        ResNet18_Weights,
        StratifiedGroupKFold,
        Subset,
        confusion_matrix,
        datasets,
        nn,
        np,
        plt,
        re,
        resnet18,
        roc_auc_score,
        roc_curve,
        torch,
        transforms,
    )


@app.cell
def _(np, torch):
    # 2. Hyperparameters
    SEED = 42
    IMG_SIZE = 128
    BATCH_SIZE = 32
    EPOCHS = 10
    BACKBONE_LR = 1e-4  # learning rate for the ResNet18 backbone
    HEAD_LR = 1e-3      # learning rate for the classification head
    FREEZE_BACKBONE = False  # whether to freeze the ResNet18 backbone during training

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    LOG_FILE = "results3.5_log.txt"
    open(LOG_FILE, "w").close()          # starts a fresh log each full run

    def log(*args):
        msg = " ".join(str(a) for a in args)
        print(msg)
        with open(LOG_FILE, "a") as f:
            f.write(msg + "\n")

    return (
        BACKBONE_LR,
        BATCH_SIZE,
        EPOCHS,
        FREEZE_BACKBONE,
        HEAD_LR,
        IMG_SIZE,
        SEED,
        device,
        log,
    )


@app.cell
def _(DATA_DIR, IMG_SIZE, datasets, transforms):
    # 3. Load the data
    # Images are greyscale X-rays, so we use 1 channel and resize them all to the same size.
    # 3. Load the data (ResNet preprocessing)
    IMAGENET_MEAN = [0.485, 0.456, 0.406]
    IMAGENET_STD = [0.229, 0.224, 0.225]

    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),   # ResNet expects 3 channels
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])

    train_full = datasets.ImageFolder(DATA_DIR / "train", transform=transform)
    test_set = datasets.ImageFolder(DATA_DIR / "test", transform=transform)
    class_names = train_full.classes  # ['NORMAL', 'PNEUMONIA'] -> labels 0 and 1
    print("Classes:", class_names)
    return class_names, test_set, train_full


@app.cell
def _(
    BATCH_SIZE,
    DataLoader,
    Path,
    SEED,
    StratifiedGroupKFold,
    Subset,
    np,
    re,
    test_set,
    train_full,
):
    # 4. Patient-level train/validation split
    def patient_id(path):
        name = Path(path).name
        m = re.match(r"person(\d+)_", name)      # pneumonia: person12_bacteria_45.jpeg
        if m:
            return f"PNEUMONIA-{m.group(1)}"
        m = re.search(r"IM-(\d+)", name)         # normal: IM-0115-0001.jpeg / NORMAL2-IM-0373-0001.jpeg
        if m:
            return f"NORMAL-{m.group(1)}"
        return f"UNKNOWN-{name}"

    groups = np.array([patient_id(p) for p, _ in train_full.samples])
    print("Unique patients:", len(set(groups)),
          "| unmatched filenames:", sum(g.startswith("UNKNOWN") for g in groups))

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(sgkf.split(np.zeros(len(groups)), train_full.targets, groups))

    overlap = set(groups[train_idx]) & set(groups[val_idx])
    print("Patients in both train and val:", len(overlap))  # must be 0
    print(f"Train: {len(train_idx)}  Val: {len(val_idx)}  "
          f"Val pneumonia share: {np.array(train_full.targets)[val_idx].mean():.3f}")


    train_set = Subset(train_full, train_idx)
    val_set = Subset(train_full, val_idx)
 
    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
 
    print(f"Train: {len(train_set)}  Val: {len(val_set)}  Test: {len(test_set)}")
    return test_loader, train_idx, train_loader, val_loader


@app.cell
def _(class_names, np, test_set):
    # 5. Check the class balance.
    test_counts = np.bincount(test_set.targets)
    print("Test class counts:", dict(zip(class_names, test_counts)))
    print(f"Majority-class baseline accuracy: {test_counts.max() / test_counts.sum():.3f}")
    return


@app.cell
def _(
    BACKBONE_LR,
    EPOCHS,
    FREEZE_BACKBONE,
    HEAD_LR,
    ResNet18_Weights,
    device,
    nn,
    np,
    resnet18,
    torch,
    train_full,
    train_idx,
):
    # 6. Define the model: pretrained ResNet18
    model = resnet18(weights=ResNet18_Weights.DEFAULT)
    model.fc = nn.Linear(model.fc.in_features, 2)   # replace the 1000-class head with 2 classes
    model = model.to(device)

    train_targets = np.array(train_full.targets)[train_idx]
    class_counts = np.bincount(train_targets)
    class_weights = torch.tensor(len(train_targets) / (2 * class_counts),
                                 dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)

    if FREEZE_BACKBONE:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith("fc.")
    model = model.to(device)

    backbone_params = [p for n, p in model.named_parameters() if not n.startswith("fc.")]
    optimizer = torch.optim.Adam([
        {"params": backbone_params, "lr": BACKBONE_LR},
        {"params": model.fc.parameters(), "lr": HEAD_LR},
    ])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    print("Trainable parameters:",
          sum(p.numel() for p in model.parameters() if p.requires_grad))   # expect about 11.2 million
    return criterion, model, optimizer, scheduler


@app.cell
def _(
    EPOCHS,
    FREEZE_BACKBONE,
    criterion,
    device,
    model,
    nn,
    optimizer,
    scheduler,
    torch,
    train_loader,
    val_loader,
):
    # 7. Train and validate
    def run_epoch(loader, train):
        model.train(train)
        if FREEZE_BACKBONE:
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()
        total_loss, correct, n = 0.0, 0, 0
        with torch.set_grad_enabled(train):
            for images, labels in loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                if train:
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                total_loss += loss.item() * len(labels)
                correct += (outputs.argmax(1) == labels).sum().item()
                n += len(labels)
        return total_loss / n, correct / n

    history = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_loss = float("inf")  # initialize to negative infinity so any loss will be better
 
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(train_loader, train=True)
        va_loss, va_acc = run_epoch(val_loader, train=False)
        scheduler.step()
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"Epoch {epoch:2d}/{EPOCHS}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  |  "
              f"val loss {va_loss:.3f} acc {va_acc:.3f} lr {scheduler.get_last_lr()[0]:.6f}")
        if va_loss < best_val_loss:       # replaces the va_acc check
                best_val_loss = va_loss
                torch.save(model.state_dict(), "best_model_resnet18_unfrozen.pt")
 
    return (history,)


@app.cell
def _(history, plt):
    # 7. Learning curves
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["train_loss"], label="train")
    axes[0].plot(history["val_loss"], label="val")
    axes[0].set_title("Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[1].plot(history["train_acc"], label="train")
    axes[1].plot(history["val_acc"], label="val")
    axes[1].set_title("Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig("outputs/stage3.5_learning_curves.png", dpi=150)
    plt.show()
    return


@app.cell
def _(
    ConfusionMatrixDisplay,
    class_names,
    confusion_matrix,
    device,
    model,
    np,
    plt,
    test_loader,
    torch,
    val_loader,
):
    # 8. Final test evaluation
    model.load_state_dict(torch.load("best_model_resnet18_unfrozen.pt", map_location=device))
    model.eval()
 
    all_preds, all_labels = [], []
    with torch.no_grad():
        for images, labels in test_loader:
            preds = model(images.to(device)).argmax(1).cpu()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.tolist())
 
    test_acc = np.mean(np.array(all_preds) == np.array(all_labels))
    print(f"\nTest accuracy: {test_acc:.3f}")
 
    cm = confusion_matrix(all_labels, all_preds)
    print("Confusion matrix (rows = true class, columns = predicted class):")
    print(cm)
 
    ConfusionMatrixDisplay(cm, display_labels=class_names).plot(cmap="Blues")
    plt.title("ResNet18 (unfrozen backbone): test set")
    plt.savefig("outputs/stage3.5_confusion_matrix.png", dpi=150)
    plt.show()
    # get model confidence scores for each image in the validation and test sets - plot ROC curves and compute AUC scores.
    def get_probs(loader):
        probs, true_labels = [], []
        with torch.no_grad():
            for batch_images, batch_labels in loader:
                logits = model(batch_images.to(device))
                p_pneumonia = torch.softmax(logits, dim=1)[:, 1]
                probs.extend(p_pneumonia.cpu().tolist())
                true_labels.extend(batch_labels.tolist())
        return np.array(probs), np.array(true_labels)


    val_probs, val_true = get_probs(val_loader)
    test_probs, test_true = get_probs(test_loader)
    print("Val:", val_probs.shape, " Test:", test_probs.shape)
    return test_probs, test_true, val_probs, val_true


@app.cell
def _(confusion_matrix):
    # 9. A metrics function (sensitivity, specificity, precision, F1)
    def compute_metrics(y_true, y_pred):
        # labels=[0, 1] guarantees a 2x2 matrix even if a class is never predicted
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
        sensitivity = tp / (tp + fn)  # of real pneumonia cases, how many we caught
        specificity = tn / (tn + fp)  # of healthy cases, how many we correctly cleared
        precision = tp / (tp + fp) if (tp + fp) else 0.0  # of pneumonia flags, how many were right
        f1 = (2 * precision * sensitivity / (precision + sensitivity)
              if (precision + sensitivity) else 0.0)
        accuracy = (tp + tn) / (tp + tn + fp + fn)
        return {
            "accuracy": accuracy,
            "sensitivity": sensitivity,
            "specificity": specificity,
            "precision": precision,
            "f1": f1,
        }

    return (compute_metrics,)


@app.cell
def _(
    compute_metrics,
    log,
    roc_auc_score,
    test_probs,
    test_true,
    val_probs,
    val_true,
):
    # 10. Metrics at the default 0.5 threshold, plus AUROC
    DEFAULT_THRESHOLD = 0.5
    val_default = compute_metrics(val_true, (val_probs >= DEFAULT_THRESHOLD).astype(int))
    test_default = compute_metrics(test_true, (test_probs >= DEFAULT_THRESHOLD).astype(int))

    # AUROC does not depend on any threshold: 1.0 is perfect ranking, 0.5 is guessing
    val_auroc = roc_auc_score(val_true, val_probs)
    test_auroc = roc_auc_score(test_true, test_probs)

    log(f"{'metric':<14}{'val':>8}{'test':>8}")
    for m in ["accuracy", "sensitivity", "specificity", "precision", "f1"]:
        log(f"{m:<14}{val_default[m]:>8.3f}{test_default[m]:>8.3f}")
    log(f"{'auroc':<14}{val_auroc:>8.3f}{test_auroc:>8.3f}")
    return DEFAULT_THRESHOLD, test_auroc, test_default, val_auroc


@app.cell
def _(
    DEFAULT_THRESHOLD,
    np,
    plt,
    roc_curve,
    test_auroc,
    test_probs,
    test_true,
    val_auroc,
    val_probs,
    val_true,
):
    # 11. ROC curve
    val_fpr, val_tpr, val_thr = roc_curve(val_true, val_probs)
    test_fpr, test_tpr, test_thr = roc_curve(test_true, test_probs)

    plt.figure(figsize=(5, 5))
    plt.plot(val_fpr, val_tpr, label=f"val (AUROC {val_auroc:.3f})")
    plt.plot(test_fpr, test_tpr, label=f"test (AUROC {test_auroc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="chance")
    # mark where the default 0.5 threshold sits on the test curve
    i_default = np.argmin(np.abs(test_thr - DEFAULT_THRESHOLD))
    plt.scatter(test_fpr[i_default], test_tpr[i_default], color="red", zorder=3,
                label="test at 0.5")
    plt.xlabel("False positive rate (1 - specificity)")
    plt.ylabel("True positive rate (sensitivity)")
    plt.title("ROC curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig("outputs/stage3.5_roc_curve.png", dpi=150)
    plt.show()
    return val_fpr, val_thr, val_tpr


@app.cell
def _(np, val_fpr, val_thr, val_tpr):
    # 12. Choose a threshold using VALIDATION data only
    # Clinical framing: missing pneumonia is worse than a false alarm, so we require a minimum
    # sensitivity and then keep as much specificity as possible.
    TARGET_SENSITIVITY = 0.95

    # roc_curve goes from strict to lenient thresholds: sensitivity only rises and specificity
    # only falls. So the FIRST point reaching the target keeps the most specificity.
    i_first_ok = np.where(val_tpr >= TARGET_SENSITIVITY)[0][0]
    chosen_threshold = val_thr[i_first_ok]

    print(f"Chosen threshold: {chosen_threshold:.3f}")
    print(f"On validation -> sensitivity {val_tpr[i_first_ok]:.3f}, "
          f"specificity {1 - val_fpr[i_first_ok]:.3f}")
    return (chosen_threshold,)


@app.cell
def _(
    chosen_threshold,
    compute_metrics,
    confusion_matrix,
    log,
    test_default,
    test_probs,
    test_true,
):
    # 13. Apply the chosen threshold to the test set (once, no going back to adjust it)
    test_pred_tuned = (test_probs >= chosen_threshold).astype(int)
    test_tuned = compute_metrics(test_true, test_pred_tuned)

    log(f"{'metric':<14}{'at 0.5':>8}{'tuned':>8}")
    for metric_name in ["accuracy", "sensitivity", "specificity", "precision", "f1"]:
        log(f"{metric_name:<14}{test_default[metric_name]:>8.3f}{test_tuned[metric_name]:>8.3f}")
    print("\nConfusion matrix at tuned threshold (rows = true, columns = predicted):")
    log(confusion_matrix(test_true, test_pred_tuned, labels=[0, 1]))
    return


if __name__ == "__main__":
    app.run()
