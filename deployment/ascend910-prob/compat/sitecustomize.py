"""Initialize service compatibility except for the opt-in CANN tiling helper."""

import os
import sys

argument = os.path.realpath(sys.argv[0]) if sys.argv else ''
skip_service = (os.environ.get('H3_PROB_COMPILER_MINIMAL_STARTUP', '0') == '1'
                and argument.startswith('/usr/local/Ascend/')
                and os.path.basename(argument) == 'ascendc_gen_tiling_struct_isolate.py')
if skip_service:
    directory = os.environ.get('H3_PROB_COMPILER_STARTUP_DIR')
    if directory:
        import json
        import time

        os.makedirs(directory, exist_ok=True)
        descriptor = os.open(os.path.join(directory, f'helper-{os.getpid()}.json'),
                             os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        try:
            os.write(descriptor, json.dumps({'pid': os.getpid(), 'ppid': os.getppid(),
                'time': time.time(), 'argv': sys.argv, 'skipped_service_setup': True,
                'torch_loaded': 'torch' in sys.modules, 'torch_npu_loaded': 'torch_npu' in sys.modules}).encode())
        finally:
            os.close(descriptor)
else:
    import importlib

    importlib.import_module('prob_service_setup')
