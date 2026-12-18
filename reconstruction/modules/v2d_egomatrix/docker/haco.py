# SPDX-License-Identifier: Apache-2.0
"""Run in a user-provisioned HACO_RELEASE environment, outside the V2D host."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    # Upstream resolves model assets relative to its own checkout.
    sys.path.insert(0, str(Path.cwd()))
    import numpy as np
    import torch
    from lib.core.config import cfg, update_config
    from lib.models.model import HACO
    from lib.utils.preprocessing import augmentation_contact
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("The upstream HACO HaMeR backbone requires CUDA")
    with np.load(args.root / "egomatrix/initial/result.npz", allow_pickle=False) as src:
        n = len(src["object_is_valid"])
    update_config(backbone_type="hamer", exp_dir=str(args.output.parent / "haco_logs"))
    model = HACO().cuda().eval()
    weights = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["state_dict"])
    mean = torch.as_tensor(cfg.MODEL.img_mean).view(3, 1, 1)
    std = torch.as_tensor(cfg.MODEL.img_std).view(3, 1, 1)
    tracks = json.loads((args.root / "hand_tracks.json").read_text())["tracks"]
    scores = {}
    with torch.inference_mode():
        for track in tracks:
            if track.get("role", "hand") != "hand":
                continue
            side = "right" if track["is_right"] else "left"
            folder = args.root / "vidihand" / str(int(track["object_id"]))
            scores[side] = np.zeros((n, 778), dtype=np.float32)
            for path in sorted(folder.glob("[0-9]*.json")):
                i = int(path.stem)
                box = json.loads(path.read_text())["bbox"]
                edge = max(box["x1"] - box["x0"], box["y1"] - box["y0"])
                bbox = [(box[a + "0"] + box[a + "1"] - edge) * 0.5 for a in "xy"] + [edge, edge]
                with Image.open(args.root / "frames" / f"{i:06d}.png") as im:
                    rgb = np.array(im.convert("RGB"))
                crop, *_ = augmentation_contact(
                    rgb, bbox, "test", enforce_flip=side == "left", bkg_color="white"
                )
                image = torch.from_numpy(np.ascontiguousarray(crop)).permute(2, 0, 1).float() / 255
                image = ((image - mean) / std).float().unsqueeze(0).cuda()
                logits = model({"input": {"image": image}}, mode="test")["contact_out"]
                scores[side][i] = logits.sigmoid().reshape(778).cpu().numpy()
    np.savez_compressed(args.output, **scores)


if __name__ == "__main__":
    main()
