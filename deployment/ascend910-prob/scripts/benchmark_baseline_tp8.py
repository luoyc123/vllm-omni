"""Run the requested 5090 comparison workload and preserve measured results."""
import argparse
import json
import time
from pathlib import Path

import av
import numpy as np
import requests

parser = argparse.ArgumentParser()
parser.add_argument('--output-dir', type=Path,
                    default=Path(__file__).resolve().parent / 'logs' / 'baseline-tp8')
root = parser.parse_args().output_dir
root.mkdir(parents=True, exist_ok=True)
base = 'http://127.0.0.1:18089/v1/videos'
form = {
    'model': '/models/MiniMax-H3/FL2VA',
    'prompt': ('A red fox walks through a misty forest at dawn. '
               'The camera slowly follows at ground level, with soft birdsong '
               'and the rustling of leaves under its paws.'),
    'width': '1344', 'height': '768', 'fps': '24', 'seconds': '5',
    'num_frames': '124', 'num_inference_steps': '8', 'seed': '1101',
    'aspect_ratio': '16:9', 'flow_shift': '12',
    'extra_params': json.dumps({'task': 't2va', 'duration': 5.0,
                                'aspect_ratio': '16:9', 'audio_flow_shift': 3.0}),
}
(root / 'request.json').write_text(json.dumps(form, indent=2))
started = time.monotonic()
response = requests.post(base, data=form, timeout=120)
response.raise_for_status()
job = response.json()
(root / 'job.json').write_text(json.dumps(job, indent=2))
print(json.dumps(job), flush=True)
while True:
    response = requests.get(f"{base}/{job['id']}", timeout=120)
    try:
        status = response.json()
    except ValueError:
        status = {'http': response.status_code, 'body': response.text}
    (root / 'status.json').write_text(json.dumps(status, indent=2))
    print(json.dumps({'elapsed_s': round(time.monotonic()-started, 2), **status}), flush=True)
    if status.get('status') == 'failed' or response.status_code >= 400:
        raise RuntimeError(status)
    if status.get('status') == 'completed':
        break
    time.sleep(15)
response = requests.get(f"{base}/{job['id']}/content", timeout=300)
response.raise_for_status()
path = root / 'output.mp4'
path.write_bytes(response.content)
with av.open(str(path)) as container:
    streams = [{'type': s.type, 'codec': s.codec_context.name,
                'duration': float(s.duration*s.time_base) if s.duration else None}
               for s in container.streams]
count, sizes = 0, set()
with av.open(str(path)) as container:
    for frame in container.decode(video=0):
        count += 1
        sizes.add((frame.width, frame.height))
        if count == 1:
            first_std = float(frame.to_ndarray(format='rgb24').std())
assert count == 124 and sizes == {(1344, 768)}, (count, sizes)
samples = 0
with av.open(str(path)) as container:
    for frame in container.decode(audio=0):
        samples += frame.samples
        assert np.isfinite(frame.to_ndarray()).all()
assert samples > 0
server_s = status['inference_time_s']
result = {'path': str(path), 'bytes': path.stat().st_size,
          'server_inference_s': server_s, 'client_total_s': time.monotonic()-started,
          'streams': streams, 'frames': count, 'sizes': sorted(sizes),
          'audio_samples_per_channel': samples, 'first_frame_rgb_std': first_std,
          'peak_memory_mb_api': status.get('peak_memory_mb')}
(root / 'validation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
