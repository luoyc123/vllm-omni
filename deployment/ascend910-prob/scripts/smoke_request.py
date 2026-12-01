"""Submit the historical small T2VA request and validate its audio/video output."""

import argparse
import json
import os
import time
from pathlib import Path

import av
import numpy as np
import requests


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--base-url', default='http://127.0.0.1:18089')
    parser.add_argument('--model', default=os.environ.get('MODEL_DIR', '/models/MiniMax-H3/FL2VA'))
    parser.add_argument('--timeout', type=float, default=7200,
                        help='Client polling deadline in seconds; does not cancel the server job.')
    args = parser.parse_args()
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=True)

    def save(name, value):
        (root / name).write_text(json.dumps(value, indent=2), encoding='utf-8')

    form = {
        'model': args.model,
        'prompt': 'A red bird flying over a calm lake with natural ambient sound.',
        'width': '256', 'height': '256', 'fps': '24', 'seconds': '4',
        'num_inference_steps': '1', 'seed': '73',
        'extra_params': json.dumps({'task': 't2va', 'duration': 4,
                                    'aspect_ratio': '1:1', 'audio_flow_shift': 3.0}),
    }
    save('request.json', form)
    base = args.base_url.rstrip('/') + '/v1/videos'
    started = time.monotonic()
    response = requests.post(base, data=form, timeout=120)
    response.raise_for_status()
    job = response.json()
    save('job.json', job)
    print(json.dumps(job), flush=True)
    while True:
        if time.monotonic() - started > args.timeout:
            raise TimeoutError(f"Client deadline exceeded; server job {job['id']} may still be running")
        response = requests.get(f"{base}/{job['id']}", timeout=120)
        response.raise_for_status()
        status = response.json()
        save('status.json', status)
        print(json.dumps({'elapsed_s': round(time.monotonic() - started, 2), **status}), flush=True)
        if status.get('status') == 'completed':
            break
        if status.get('status') in ('failed', 'cancelled', 'canceled'):
            raise RuntimeError(status)
        time.sleep(15)

    response = requests.get(f"{base}/{job['id']}/content", timeout=300)
    response.raise_for_status()
    path = root / 'output.mp4'
    path.write_bytes(response.content)
    with av.open(str(path)) as container:
        streams = [{'type': stream.type, 'codec': stream.codec_context.name,
                    'duration': float(stream.duration * stream.time_base)
                    if stream.duration is not None else None}
                   for stream in container.streams]
    count, sizes, first_std = 0, set(), None
    with av.open(str(path)) as container:
        for frame in container.decode(video=0):
            count += 1
            sizes.add((frame.width, frame.height))
            if count == 1:
                first_std = float(frame.to_ndarray(format='rgb24').std())
    if count != 107 or sizes != {(256, 256)}:
        raise ValueError(f'Unexpected video: {count} frames, sizes={sizes}')
    samples = 0
    with av.open(str(path)) as container:
        for frame in container.decode(audio=0):
            samples += frame.samples
            if not np.isfinite(frame.to_ndarray()).all():
                raise ValueError('Audio contains NaN or Inf')
    if samples == 0:
        raise ValueError('No decoded audio samples')
    result = {'path': str(path), 'bytes': path.stat().st_size,
              'client_total_s': time.monotonic() - started,
              'server_inference_s': status.get('inference_time_s'),
              'streams': streams, 'frames': count, 'sizes': sorted(sizes),
              'audio_samples_per_channel': samples, 'first_frame_rgb_std': first_std}
    save('validation.json', result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
