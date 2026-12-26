"""Run the authors' kitti_2015_generate_depth.py with a sorted directory listing.

The script pairs disparity and calibration files by zipping two os.listdir() results, and the order
of os.listdir() is arbitrary. Sorting is the only change.
"""
import os
import runpy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_listdir = os.listdir
os.listdir = lambda path='.': sorted(_listdir(path))
runpy.run_path(os.path.join(ROOT, 'dataloader', 'data_preprocessing', 'kitti_2015_generate_depth.py'),
               run_name='__main__')
