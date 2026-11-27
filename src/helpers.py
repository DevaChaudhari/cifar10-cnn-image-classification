class TransformedTensorDataset(Dataset):
    def __init__(self, x, y, transform=None):
        self.x = x
        self.y = y
        self.transform = transform

    def __getitem__(self, idx):
        x = self.x[idx]
        # apply transforms if provided
        if self.transform:
            x = self.transform(x)
        return x, self.y[idx]

    def __len__(self):
        return len(self.x)


def subset_to_tensors(dataset, subset, label_map):
    # image tensors of a random_split() subset with the new (grouped) labels
    idx = subset.dataset[subset.indices]
    x = torch.stack([dataset[i][0] for i in idx])
    y = label_map[torch.as_tensor(dataset.targets)[idx]]
    return x, y


# shows percentage of class labels in mini-batches across the dataset
def count_freq_in_batch(data_loader, labels, data_len):
    from collections import Counter as cnt
    for label in labels:
        it = iter(data_loader)
        s = sum([cnt((list(t[1].squeeze().numpy())))[label] for t in it])
        print('freq of label %.1f = %.2f' % (label, (s / data_len) * 100))


def show_images(image_lst, titles=None, grid=False, num_cols=8, figsize=(20, 8), font_sz=12, cmap='gray'):
    num_images = len(image_lst)
    num_cols = min(num_images, num_cols)
    num_rows = int(num_images / num_cols) + (1 if num_images % num_cols != 0 else 0)
    fig, axes = plt.subplots(num_rows, num_cols, figsize=figsize)
    if isinstance(axes, np.ndarray):
        axes_lst = list(axes.flat)
    else:
        axes_lst = [axes]
    for i in range(num_images):
        img = image_lst[i]
        title = titles[i] if titles is not None else 'Image %d' % (i)
        axes_lst[i].imshow(img, cmap=cmap)
        axes_lst[i].set_title(title, fontsize=font_sz)
        axes_lst[i].grid(grid)
    fig.tight_layout()


def evaluate_model(mb, x, y, class_names, set_name, transform=None, batch_size=256):
    # normalise the images first if the model was trained on normalised images
    if transform:
        x = transform(x)
    # apply the model to the images in mini-batches (much faster than one image at a time)
    with torch.no_grad():
        predictions = torch.cat([torch.as_tensor(mb.predict(x[i:i + batch_size]))
                                 for i in range(0, len(x), batch_size)])
    # convert predictions to probabilities and get predicted class labels
    probab = nn.Softmax(dim=1)(predictions)
    y_pred = torch.argmax(probab, dim=1)

    correct = (y_pred == y).float()
    accuracy = correct.mean()
    print(f'Overall accuracy on the {set_name}: {accuracy.item():.4f}')

    # raw and normalised confusion matrices
    fig, ax = plt.subplots(1, 2, figsize=(16, 6))
    ConfusionMatrixDisplay.from_predictions(y, y_pred, ax=ax[0])
    ax[0].xaxis.set_ticklabels(class_names)
    ax[0].yaxis.set_ticklabels(class_names)
    ax[0].grid(False)
    ax[0].set_title(set_name + ' (raw numbers)')
    ConfusionMatrixDisplay.from_predictions(y, y_pred, normalize='true', ax=ax[1])
    ax[1].xaxis.set_ticklabels(class_names)
    ax[1].yaxis.set_ticklabels(class_names)
    ax[1].grid(False)
    ax[1].set_title(set_name + ' (normalised)')
    fig.tight_layout()
    return accuracy.item()
