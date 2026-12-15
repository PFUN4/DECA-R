"""Val-only temporal info file for StreamPETR with the repo's own converter function (_fill_trainval_infos), unchanged.
The converter builds each entry from that sample's own records; only frame_idx depends on iteration order, and it resets at
each scene's last sample. Restricting nusc.sample to the val scenes, in their original order and with every scene whole,
therefore gives the same val entries as the full run, without the 28,130 train samples (each reads six images).
Checked here: 150 scenes, 6,019 samples, frame_idx = 0..n-1 within every scene, timestamps increasing."""
import sys, collections
sys.path.insert(0, '/home/local/data/friday/third_party/StreamPETR/tools')
import mmcv
from nuscenes import NuScenes
from nuscenes.utils import splits
from data_converter import nuscenes_converter as C
ROOT = '/home/local/data/friday/deca_streampetr_v1/data/nuscenes'
nusc = NuScenes(version='v1.0-trainval', dataroot=ROOT, verbose=True)
val = {s['token'] for s in nusc.scene if s['name'] in set(splits.val)}
class ValView:
    """The converter loops over .sample; everything else (get(), get_sample_data(), box_velocity(), ...) goes to the
    untouched NuScenes object. Replacing nusc.sample itself is wrong: get() finds records by their position in that list."""
    def __init__(self, n, samples): self._n, self.sample = n, samples
    def __getattr__(self, k): return getattr(self._n, k)
view = ValView(nusc, [s for s in nusc.sample if s['scene_token'] in val])
tr, va = C._fill_trainval_infos(view, set(), val, False, max_sweeps=10)
for i in va[:50]:                                   # spot check: entries match the sample records they claim to be
    s = nusc.get('sample', i['token']); assert s['scene_token'] == i['scene_token'] and s['timestamp'] == i['timestamp']
assert not tr and len(va) == 6019, (len(tr), len(va))
by = collections.defaultdict(list)
for i in va: by[i['scene_token']].append(i)
assert len(by) == 150
for s, v in by.items():
    assert [i['frame_idx'] for i in v] == list(range(len(v))), s
    assert [i['timestamp'] for i in v] == sorted(i['timestamp'] for i in v), s
mmcv.dump(dict(infos=va, metadata=dict(version='v1.0-trainval')), ROOT + '/nuscenes2d_temporal_infos_val.pkl')
print('VAL INFOS DONE', len(va), 'samples', len(by), 'scenes')
