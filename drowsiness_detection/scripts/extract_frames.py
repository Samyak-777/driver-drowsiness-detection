# scripts/extract_frames.py
import cv2
import os
import glob
import argparse
from tqdm import tqdm

def extract_frames(video_path: str, output_dir: str, fps: int = 15):
    """
    Extract frames from a video at a specified FPS.
    Optimized for creating sequential or static datasets from raw video archives.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"Error opening video: {video_path}")
        return

    original_fps = cap.get(cv2.CAP_PROP_FPS)
    if original_fps == 0:
        return
        
    frame_interval = max(1, int(round(original_fps / fps)))
    
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    frame_count = 0
    saved_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_count % frame_interval == 0:
            out_path = os.path.join(output_dir, f"{video_name}_frame_{saved_count:05d}.jpg")
            cv2.imwrite(out_path, frame)
            saved_count += 1

        frame_count += 1

    cap.release()

def process_directory(input_dir: str, output_dir: str, fps: int = 15):
    video_files = glob.glob(os.path.join(input_dir, "**", "*.mp4"), recursive=True)
    video_files += glob.glob(os.path.join(input_dir, "**", "*.avi"), recursive=True)

    print(f"Found {len(video_files)} videos. Extracting at {fps} FPS...")
    for video in tqdm(video_files):
        # preserve directory structure relative to input_dir
        rel_path = os.path.relpath(os.path.dirname(video), input_dir)
        out_path = os.path.join(output_dir, rel_path)
        extract_frames(video, out_path, fps)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="Input directory containing videos")
    parser.add_argument("--output", type=str, required=True, help="Output directory for extracted frames")
    parser.add_argument("--fps", type=int, default=15, help="Target FPS for extraction")
    args = parser.parse_args()

    process_directory(args.input, args.output, args.fps)
