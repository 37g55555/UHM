import argparse
import json
import re
import sys
from pathlib import Path

import torch
from pytorch3d.io import save_obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--subject_id', required=True)
    args = parser.parse_args()
    if not re.fullmatch(r'[A-Za-z0-9_-]+', args.subject_id):
        parser.error('subject_id must be a simple name')

    avatar_dir = Path(__file__).resolve().parents[1]
    uhm_dir = avatar_dir / 'common' / 'utils' / 'UHM'
    pose_json = avatar_dir / 'main' / 'PoseParams' / '0.json'
    result_dir = avatar_dir / 'output' / 'result' / args.subject_id
    id_json = result_dir / 'id_code.json'
    output_dir = result_dir / 'rest'

    sys.path.insert(0, str(avatar_dir / 'common'))
    from utils.UHM.uhm import UHM

    with pose_json.open() as handle:
        pose = json.load(handle)
    with id_json.open() as handle:
        id_code = json.load(handle)

    root = torch.tensor(pose['root_pose'], dtype=torch.float32, device='cuda').reshape(1, 3, 3)
    hand = torch.tensor(pose['hand_pose'], dtype=torch.float32, device='cuda').reshape(1, 23, 3, 3)
    code = torch.tensor(id_code, dtype=torch.float32, device='cuda').reshape(1, 32)
    model = UHM(str(uhm_dir)).cuda().eval()
    output_dir.mkdir(parents=True, exist_ok=True)
    faces = torch.tensor(model.face, dtype=torch.int64)
    with torch.no_grad():
        mesh_local, _ = model(root, hand, code)
    output_path = output_dir / 'posed_local.obj'
    save_obj(output_path, mesh_local[0].cpu(), faces)
    print(output_path)


if __name__ == '__main__':
    main()
