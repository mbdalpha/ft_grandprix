#!/usr/bin/env python3
# prepare existing tracks for multi-track RL training
#
# creates rendered_tracks/{name}/ directories with chunked heightfields
# and MJCF models.
#
# usage: python -m rl_training.generate_tracks

import os
import sys
import shutil
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def _prepare_track_assets(
    track_name,
    png_path,
    svg_path,
    output_base,
    template_dir,
    scale=2.0,
    rangefinders=90,
    verbose=True,
):
    from ft_grandprix.chunk import chunk
    from ft_grandprix.map import produce_mjcf
    from rl_training.generate_training_model import generate as gen_training

    track_dir = os.path.join(output_base, track_name)
    os.makedirs(track_dir, exist_ok=True)

    chunks_dir = os.path.join(track_dir, "chunks")

    if verbose:
        print(f"  Chunking {png_path} → {chunks_dir}")

    old_cwd = os.getcwd()
    os.chdir(track_dir)
    os.makedirs("rendered", exist_ok=True)
    chunk(
        image_path=png_path,
        output_dir=chunks_dir,
        chunk_width=20,
        chunk_height=20,
        verbose=False,
        scale=scale,
        force=True,
    )
    os.chdir(old_cwd)

    single_car = [
        {
            "driver": "drivers.rl_driver",
            "name": "training",
            "icon": "blank.png",
            "primary": [0.0, 0.0, 0.0],
            "secondary": [0.0, 0.0, 0.0],
        }
    ]

    metadata_path = os.path.join(chunks_dir, "metadata.json")

    if verbose:
        print(f"  Generating MJCF → {track_dir}/car.xml")

    produce_mjcf(
        template_path=os.path.join(template_dir, "mushr.em.xml"),
        cars=single_car,
        metadata_path=metadata_path,
        output_dir=track_dir,
        rangefinders=rangefinders,
    )

    if verbose:
        print(f"  Generating training model")

    gen_training(
        src_dir=track_dir,
        out_dir=track_dir,
    )

    dest_svg = os.path.join(track_dir, f"{track_name}-path.svg")
    if os.path.abspath(svg_path) != os.path.abspath(dest_svg):
        shutil.copy2(svg_path, dest_svg)

    if verbose:
        print(f"  Track '{track_name}' ready at {track_dir}")

    return track_dir


def main():
    parser = argparse.ArgumentParser(
        description="Prepare existing tracks for multi-track RL training"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=os.path.join(PROJECT_ROOT, "rendered_tracks"),
    )
    parser.add_argument("--rangefinders", type=int, default=90)
    args = parser.parse_args()

    template_dir = os.path.join(PROJECT_ROOT, "template")
    output_base = args.output_dir
    os.makedirs(output_base, exist_ok=True)

    tracks_generated = []

    existing_tracks = ["track", "circle", "small-circle", "inkscape"]
    for name in existing_tracks:
        png_path = os.path.join(template_dir, f"{name}.png")
        svg_path = os.path.join(template_dir, f"{name}-path.svg")
        if not os.path.exists(png_path):
            print(f"WARNING: {png_path} not found, skipping '{name}'")
            continue
        if not os.path.exists(svg_path):
            print(f"WARNING: {svg_path} not found, skipping '{name}'")
            continue

        print(f"\n[{len(tracks_generated)+1}] Preparing track: {name}")
        _prepare_track_assets(
            track_name=name,
            png_path=png_path,
            svg_path=svg_path,
            output_base=output_base,
            template_dir=template_dir,
            rangefinders=args.rangefinders,
        )
        tracks_generated.append(name)

    print(f"\n{'='*60}")
    print(f"Prepared {len(tracks_generated)} tracks in {output_base}/")
    for t in tracks_generated:
        print(f"  - {t}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
