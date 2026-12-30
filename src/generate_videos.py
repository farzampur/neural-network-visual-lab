import argparse
from .visuals import make_all
if __name__ == "__main__":
    parser=argparse.ArgumentParser(description="Generate training and testing MP4 animations.")
    parser.add_argument("--output-dir",default="outputs/videos")
    args=parser.parse_args()
    accuracy=make_all(args.output_dir)
    print(f"Test accuracy on synthetic data: {accuracy:.3f}")
