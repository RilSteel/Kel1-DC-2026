from PIL import ImageOps
from torchvision import transforms


class SquarePad:
    def __init__(self, fill=(124, 116, 104)):
        self.fill = fill

    def __call__(self, image):
        width, height = image.size
        max_size = max(width, height)

        pad_left = (max_size - width) // 2
        pad_right = max_size - width - pad_left
        pad_top = (max_size - height) // 2
        pad_bottom = max_size - height - pad_top

        padding = (pad_left, pad_top, pad_right, pad_bottom)

        return ImageOps.expand(image, border=padding, fill=self.fill)


def get_train_transform(img_size=224):
    return transforms.Compose([
        SquarePad(fill=(124, 116, 104)),
        transforms.Resize((img_size, img_size)),

        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10, fill=(124, 116, 104)),
        transforms.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.2
        ),

        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])


def get_val_transform(img_size=224):
    return transforms.Compose([
        SquarePad(fill=(124, 116, 104)),
        transforms.Resize((img_size, img_size)),

        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])