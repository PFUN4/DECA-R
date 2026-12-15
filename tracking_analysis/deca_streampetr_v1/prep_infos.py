"""Val/train temporal info files for StreamPETR, generated locally with the repo's own converter (we do not load the
pickles from its release page: a downloaded pickle can run code). trainval only (no test split on disk).
Writes into the workspace data/nuscenes/ (symlinks to the PCP-MV dataset folders), never into the dataset itself."""
import sys
sys.path.insert(0, '/home/local/data/friday/third_party/StreamPETR/tools')
from data_converter import nuscenes_converter
nuscenes_converter.create_nuscenes_infos('/home/local/data/friday/deca_streampetr_v1/data/nuscenes', 'nuscenes2d', version='v1.0-trainval', max_sweeps=10)
print('INFOS DONE')
