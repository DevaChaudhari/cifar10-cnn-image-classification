def build_m2(dropout=0.0, pool=nn.MaxPool2d):
    # m2: two convolution blocks (conv -> ReLU -> pooling) and two fully connected layers
    # dropout > 0 adds dropout before both linear layers; pool sets the pooling layer type
    model = nn.Sequential()
    # Block 1: 3@32x32 -> 32@16x16
    model.add_module('conv1', nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1))
    model.add_module('relu1', nn.ReLU())
    model.add_module('pool1', pool(kernel_size=2))
    # Block 2: 32@16x16 -> 64@8x8
    model.add_module('conv2', nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1))
    model.add_module('relu2', nn.ReLU())
    model.add_module('pool2', pool(kernel_size=2))
    # Classification (fully connected layers)
    model.add_module('flatten', nn.Flatten())
    if dropout > 0:
        model.add_module('dropout1', nn.Dropout(p=dropout))
    model.add_module('fc1', nn.Linear(in_features=64 * 8 * 8, out_features=128))
    model.add_module('relu3', nn.ReLU())
    if dropout > 0:
        model.add_module('dropout2', nn.Dropout(p=dropout))
    # Output layer
    model.add_module('fc2', nn.Linear(in_features=128, out_features=5))
    return model


def build_m3():
    # m3: same as m2 plus a third convolution block (64 -> 128 channels)
    model = nn.Sequential()
    # Block 1: 3@32x32 -> 32@16x16
    model.add_module('conv1', nn.Conv2d(in_channels=3, out_channels=32, kernel_size=3, padding=1))
    model.add_module('relu1', nn.ReLU())
    model.add_module('maxp1', nn.MaxPool2d(kernel_size=2))
    # Block 2: 32@16x16 -> 64@8x8
    model.add_module('conv2', nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1))
    model.add_module('relu2', nn.ReLU())
    model.add_module('maxp2', nn.MaxPool2d(kernel_size=2))
    # Block 3: 64@8x8 -> 128@4x4
    model.add_module('conv3', nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, padding=1))
    model.add_module('relu3', nn.ReLU())
    model.add_module('maxp3', nn.MaxPool2d(kernel_size=2))
    # Classification (fully connected layers)
    model.add_module('flatten', nn.Flatten())
    model.add_module('fc1', nn.Linear(in_features=128 * 4 * 4, out_features=128))
    model.add_module('relu4', nn.ReLU())
    # Output layer
    model.add_module('fc2', nn.Linear(in_features=128, out_features=5))
    return model
