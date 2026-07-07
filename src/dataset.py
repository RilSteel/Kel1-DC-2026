from PIL import Image
from torch.utils.data import Dataset


class WasteImageDataset(Dataset):
    def __init__(self, dataframe, transform=None, is_test=False):
        self.dataframe = dataframe.reset_index(drop=True)
        self.transform = transform
        self.is_test = is_test

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]

        image = Image.open(row["filepath"]).convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        if self.is_test:
            return image, row["id"]

        label = int(row["label"])
        return image, label