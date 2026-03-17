#!/usr/bin/env python3
# generate a training-specific MJCF model for MJWarp GPU training
#
# the existing rendered/car.xml has icon texture refs that fail headlessly.
# this creates a cleaned-up rendered/car_training.xml.
#
# usage: python -m rl_training.generate_training_model

import os
import sys
import re
import json
import argparse

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)


def generate(src_dir=None, out_dir=None):
    if src_dir is None:
        src_dir = os.path.join(PROJECT_ROOT, "rendered")
    if out_dir is None:
        out_dir = src_dir

    src_xml = os.path.join(src_dir, "car.xml")
    src_json = os.path.join(src_dir, "car.json")

    if not os.path.exists(src_xml):
        print(f"ERROR: {src_xml} not found.")
        print("Run the simulator first to generate the rendered model.")
        sys.exit(1)

    with open(src_xml) as f:
        xml = f.read()
    with open(src_json) as f:
        meta = json.load(f)

    # strip icon textures/materials/sites that break headless loading
    xml = re.sub(
        r'\s*<texture[^>]*name="car #\d+ icon"[^>]*/>\s*\n?', "\n", xml
    )
    xml = re.sub(
        r'\s*<!--\s*<texture[^>]*name="car #\d+ icon"[^>]*/?\s*-->\s*\n?',
        "\n",
        xml,
    )
    xml = re.sub(
        r'\s*<material[^>]*name="car #\d+ icon"[^>]*/>\s*\n?', "\n", xml
    )
    xml = re.sub(
        r'\s*<!--\s*<material[^>]*name="car #\d+ icon"[^>]*/?\s*-->\s*\n?',
        "\n",
        xml,
    )
    xml = re.sub(
        r'\s*<site[^>]*material="car #\d+ icon"[^>]*/>\s*\n?', "\n", xml
    )
    xml = re.sub(r'\s*texturedir="[^"]*"', "", xml)

    out_xml = os.path.join(out_dir, "car_training.xml")
    out_json = os.path.join(out_dir, "car_training.json")

    with open(out_xml, "w") as f:
        f.write(xml)

    training_meta = {
        "rangefinders": meta.get("rangefinders", 90),
        "source": "car.xml",
        "description": "Cleaned model for headless GPU training (no icon textures)",
    }
    with open(out_json, "w") as f:
        json.dump(training_meta, f, indent=2)

    print(f"Generated training model: {out_xml}")
    print(f"Training metadata:        {out_json}")

    # verify
    try:
        import mujoco

        model = mujoco.MjModel.from_xml_path(out_xml)
        data = mujoco.MjData(model)

        print(f"\nnq={model.nq}, nv={model.nv}, nu={model.nu}")
        print(f"nbody={model.nbody}, ngeom={model.ngeom}")
        print(f"nsensor={model.nsensor}, nsensordata={model.nsensordata}")
        print(f"timestep={model.opt.timestep}")

        for i in range(model.nu):
            name = model.actuator(i).name
            print(f"  actuator[{i}]: {name}")

        n_rf = sum(
            1
            for i in range(model.nsensor)
            if "rangefinder" in model.sensor(i).name
        )
        print(f"  rangefinder sensors: {n_rf}")

        mujoco.mj_forward(model, data)
        print("\nVerification PASSED")

    except Exception as e:
        print(f"\nWARNING: verification failed: {e}")
        print("The model may still work on Colab with MJWarp.")

    return out_xml


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate training-specific MJCF model"
    )
    parser.add_argument("--src-dir", type=str, default=None)
    parser.add_argument("--out-dir", type=str, default=None)
    cli_args = parser.parse_args()
    generate(
        src_dir=cli_args.src_dir,
        out_dir=cli_args.out_dir,
    )
