"""Download KITTI 2015 (official host), the authors' json files and the released model into DATA_DIR.

About 2.1 GB. KITTI is published under CC BY-NC-SA 3.0 (http://www.cvlibs.net/datasets/kitti/);
nothing of it is part of this repository. Interrupted downloads continue where they stopped.
"""
import glob
import os
import shutil
import zipfile

import gdown
import requests

DATA = os.environ.get('DATA_DIR', '/data')
KITTI = 'https://s3.eu-central-1.amazonaws.com/avg-kitti/'
ARCHIVES = {'data_scene_flow_calib.zip': 1631055, 'data_semantics.zip': 327699796, 'data_scene_flow.zip': 1681488619}
MODEL_ID = '15ukbe6c3h3VG80DSn3nUxvXB4rFtCk3U'
JSON_FOLDER = 'https://drive.google.com/drive/folders/1vpZGir2teKx1ZBALy5LQb9oXwSXQmWqx'


def download(name, size):
    path = os.path.join(DATA, 'dl', name)
    have = os.path.getsize(path) if os.path.exists(path) else 0
    if have < size:
        print(f'{name}: {(size - have) / 1e6:.0f} MB to download')
        with requests.get(KITTI + name, headers={'Range': f'bytes={have}-'}, stream=True, timeout=60) as reply:
            reply.raise_for_status()
            with open(path, 'ab') as dst:
                for block in reply.iter_content(1 << 20):
                    dst.write(block)
    if os.path.getsize(path) != size:
        raise SystemExit(f'{path} is incomplete, start this script again')
    return path


def main():
    dataset = os.path.join(DATA, 'Dataset', 'kitti_2015')
    jsons = os.path.join(DATA, 'dl', 'json_kitti_2015')
    for d in (dataset, jsons, os.path.join(DATA, 'weights')):
        os.makedirs(d, exist_ok=True)
    model = os.path.join(DATA, 'dl', 'model.zip')
    if not os.path.exists(model):
        gdown.download(id=MODEL_ID, output=model)
    with zipfile.ZipFile(model) as z:
        z.extractall(os.path.join(DATA, 'weights'))
    if not glob.glob(os.path.join(jsons, '**', '*.json'), recursive=True):
        gdown.download_folder(url=JSON_FOLDER, output=jsons)
    for f in glob.glob(os.path.join(jsons, '**', '*.json'), recursive=True):
        shutil.copy(f, dataset)
    for name, size in ARCHIVES.items():
        with zipfile.ZipFile(download(name, size)) as z:
            for member in z.namelist():
                if member.startswith('training/') and not os.path.exists(os.path.join(dataset, member)):
                    z.extract(member, dataset)
    print('data ready in', DATA)


if __name__ == '__main__':
    main()
