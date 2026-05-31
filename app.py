import argparse
from pathlib import Path

from rembg import remove
from PIL import Image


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

    input_image = Image.open(args.input_path).convert("RGBA")

    # get the pixel information
    removed = remove(input_image).convert("RGBA")

    # apply Alpha channel of the output "removed" above to the original
    input_image.putalpha(removed.getchannel("A"))
    input_image.save(output_path)


if __name__ == "__main__":
    main()
