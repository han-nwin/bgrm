import argparse
from pathlib import Path

from PIL import Image
import torch
from torchvision import transforms
from transformers import AutoModelForImageSegmentation


def parse_args():
    parser = argparse.ArgumentParser(description="Remove the background from an image.")
    parser.add_argument("input_path", help="Path to the input image.")
    parser.add_argument(
        "-o",
        "--output",
        default="./output.png",
        help="Path for the output image. Defaults to ./output.png.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    model = (
        AutoModelForImageSegmentation.from_pretrained(
            "briaai/RMBG-2.0", trust_remote_code=True
        )
        .eval()
        .to(device)
    )

    # Data settings
    image_size = (1024, 1024)
    transform_image = transforms.Compose(
        [
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ]
    )

    image = Image.open(args.input_path).convert("RGB")
    input_images = transform_image(image).unsqueeze(0).to(device)

    # Prediction
    with torch.no_grad():
        preds = model(input_images)[-1].sigmoid().cpu()
    pred = preds[0].squeeze()
    pred_pil = transforms.ToPILImage()(pred)
    mask = pred_pil.resize(image.size)
    image = image.convert("RGBA")
    image.putalpha(mask)

    image.save(output_path)
    print(f"Saved {output_path}")


if __name__ == "__main__":
    main()
