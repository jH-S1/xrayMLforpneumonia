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

    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve
    from sklearn.model_selection import train_test_split
    from torch.utils.data import DataLoader, Subset
    from torchvision import datasets, transforms

    DATA_DIR = Path(
        r"C:\Users\jholl\.cache\kagglehub\datasets\paultimothymooney"
        r"\chest-xray-pneumonia\versions\2\chest_xray"
    )
    return (
        ConfusionMatrixDisplay,
        DATA_DIR,
        DataLoader,
        Subset,
        confusion_matrix,
        datasets,
        nn,
        np,
        plt,
        roc_auc_score,
        roc_curve,
        torch,
        train_test_split,
        transforms,
    )


@app.cell
def _(np, torch):
    # 2. Hyperparameters
    SEED = 42
    IMG_SIZE = 128
    BATCH_SIZE = 32
    EPOCHS = 10
    LEARNING_RATE = 1e-3

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)
    return BATCH_SIZE, EPOCHS, IMG_SIZE, LEARNING_RATE, SEED, device


@app.cell
def _(DATA_DIR, IMG_SIZE, datasets, transforms):
    # 3. Load the data
    # Images are greyscale X-rays so 1 channel and resize them all to the same size.
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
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
    SEED,
    Subset,
    np,
    test_set,
    train_full,
    train_test_split,
):

    # 4. Train and validate (definitions)
    # The dataset's own 'val' folder only has 16 images, which is too small to be useful.
    # Create a proper validation set (20%) out of train, keeping class balance.
    train_idx, val_idx = train_test_split(
        np.arange(len(train_full)),
        test_size=0.2,
        stratify=train_full.targets,
        random_state=SEED,
    )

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
    print("(A model that always predicts the bigger class scores this, so your CNN must beat it.)")
    return


@app.cell
def _(LEARNING_RATE, device, nn, np, torch, train_full, train_idx):
    # 6. Define the model
    class SimpleCNN(nn.Module):
        def __init__(self):
            super().__init__()
 
            def block(in_ch, out_ch):
                return nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(),
                    nn.MaxPool2d(2),
                )
 
            self.features = nn.Sequential(block(1, 16), block(16, 32), block(32, 64))
            self.pool = nn.AdaptiveAvgPool2d(1)
            self.classifier = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(64, 2))
 
        def forward(self, x):
            return self.classifier(self.pool(self.features(x)))
 
 
    model = SimpleCNN().to(device)
    train_targets = np.array(train_full.targets)[train_idx]
    class_counts = np.bincount(train_targets)
    class_weights = torch.tensor(len(train_targets) / (2 * class_counts),
                                 dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    print("Class weights:", class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    return criterion, model, optimizer


@app.cell
def _(
    EPOCHS,
    criterion,
    device,
    model,
    optimizer,
    torch,
    train_loader,
    val_loader,
):
    # 7. Train and validate
    def run_epoch(loader, train):
        model.train(train)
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
    best_val_acc = 0.0
 
    for epoch in range(1, EPOCHS + 1):
        tr_loss, tr_acc = run_epoch(train_loader, train=True)
        va_loss, va_acc = run_epoch(val_loader, train=False)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"Epoch {epoch:2d}/{EPOCHS}  train loss {tr_loss:.3f} acc {tr_acc:.3f}  |  "
              f"val loss {va_loss:.3f} acc {va_acc:.3f}")
        if va_acc > best_val_acc:  # keep the best model, chosen on validation data only
            best_val_acc = va_acc
            torch.save(model.state_dict(), "best_model.pt")
 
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
    plt.savefig("stage2_learning_curves.png", dpi=150)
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
    model.load_state_dict(torch.load("best_model.pt", map_location=device))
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
    plt.title("Baseline CNN: test set")
    plt.savefig("stage2_confusion_matrix.png", dpi=150)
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
        sensitivity = tp / (tp + fn)  # true positives
        specificity = tn / (tn + fp)  # true negatives 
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

    val_auroc = roc_auc_score(val_true, val_probs)
    test_auroc = roc_auc_score(test_true, test_probs)

    print(f"{'metric':<14}{'val':>8}{'test':>8}")
    for m in ["accuracy", "sensitivity", "specificity", "precision", "f1"]:
        print(f"{m:<14}{val_default[m]:>8.3f}{test_default[m]:>8.3f}")
    print(f"{'auroc':<14}{val_auroc:>8.3f}{test_auroc:>8.3f}")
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
    plt.savefig("stage2_roc_curve.png", dpi=150)
    plt.show()
    return val_fpr, val_thr, val_tpr


@app.cell
def _(np, val_fpr, val_thr, val_tpr):
    # 12. Choose a threshold using VALIDATION data only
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
    test_default,
    test_probs,
    test_true,
):
    # 13. Apply the chosen threshold to the test set
    test_pred_tuned = (test_probs >= chosen_threshold).astype(int)
    test_tuned = compute_metrics(test_true, test_pred_tuned)

    print(f"{'metric':<14}{'at 0.5':>8}{'tuned':>8}")
    for metric_name in ["accuracy", "sensitivity", "specificity", "precision", "f1"]:
        print(f"{metric_name:<14}{test_default[metric_name]:>8.3f}{test_tuned[metric_name]:>8.3f}")

    print("\nConfusion matrix at tuned threshold (rows = true, columns = predicted):")
    print(confusion_matrix(test_true, test_pred_tuned, labels=[0, 1]))
    return


if __name__ == "__main__":
    app.run()
