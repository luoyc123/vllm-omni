"""Check launcher configuration and compiler-helper isolation without a model."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix='h3-v06-launcher-') as directory:
        root = Path(directory)
        capture = root / 'capture.py'
        capture.write_text('import json,os,sys\nprint(json.dumps({"arguments":sys.argv[1:],"environment":dict(os.environ)}))\n')
        executable = root / 'vllm'
        executable.write_text(f'#!/bin/bash\nexec {sys.executable} -S {capture} "$@"\n')
        executable.chmod(0o755)
        env = os.environ.copy()
        for key in list(env):
            if key.startswith(('H3_', 'ASCEND_CACHE_PATH', 'ASCEND_GLOBAL_LOG_LEVEL')):
                del env[key]
        env.update(PATH=str(root) + ':' + env['PATH'], H3_RUN_DIR=str(root / 'request'),
                   H3_PROB_DENOISE_TIMING_DIR='/clear-me', H3_PROB_MLP_UP_REFERENCE_DIR='/clear-me',
                   H3_PROB_NATIVE_VALIDATE='1', H3_PROB_RESTORE_RELEASED_WEIGHTS='1',
                   H3_PROB_STAGE_POLICY_FILE='/clear-me')
        script = '''source() {
case "$1" in
 */env.sh) return 0 ;;
 *) builtin source "$@" ;;
esac
}
export -f source
bash "$1" --port 18090
'''
        result = subprocess.run(['bash', '-c', script, 'check', str(PROJECT / 'scripts/start-v061-sequential.sh')],
                                env=env, capture_output=True, text=True, check=True)
        data = json.loads(result.stdout)
        values = data['environment']
        expected = {'H3_PROB_NATIVE_ROWMAX': 'query64_split', 'H3_PROB_PRECOMPILED_NORM': '1',
                    'H3_PROB_PRECOMPILED_NORM_LAYOUT': '1', 'H3_PROB_COMPILER_MINIMAL_STARTUP': '1',
                    'H3_PROB_RUNTIME_MOVEMENT': '1', 'H3_PROB_RUNTIME_CAST': '1', 'H3_PROB_RUNTIME_ROPE': '1',
                    'H3_PROB_LINEAR_INPUT_CORE': '1', 'H3_PROB_BATCH_FINITE_FLAGS': '1',
                    'H3_PROB_MODULATION_FUSION': 'all', 'H3_PROB_STAGE_POLICY': 'text',
                    'ASCEND_GLOBAL_LOG_LEVEL': '3'}
        assert all(values[k] == v for k, v in expected.items())
        for prefix in ['ATTN', 'QKV', 'MLP_UP', 'MLP_DOWN', 'ATTN_OUT']:
            assert values[f'H3_PROB_{prefix}_FP16'] == values[f'H3_PROB_{prefix}_FP16_CHECK'] == '1'
        assert not any(k in values for k in ['H3_PROB_DENOISE_TIMING_DIR', 'H3_PROB_NATIVE_VALIDATE', 'H3_PROB_MLP_UP_REFERENCE_DIR',
                                              'H3_PROB_STAGE_POLICY_FILE', 'H3_PROB_RESTORE_RELEASED_WEIGHTS'])
        assert values['H3_PROB_ROWMAX_CACHE'] == str(PROJECT / 'runtime/query64-attention')
        assert '--enforce-eager' in data['arguments'] and data['arguments'][-2:] == ['--port', '18090']
        retry = subprocess.run(['bash', '-c', script, 'check', str(PROJECT / 'scripts/start-v061-sequential.sh')],
                               env=env, capture_output=True, text=True)
        assert retry.returncode != 0
        env['H3_RUN_DIR'] = str(root / 'full')
        env['H3_PROB_STAGE_POLICY'] = 'full'
        full = subprocess.run(['bash', '-c', script, 'check', str(PROJECT / 'scripts/start-v061-sequential.sh')],
                              env=env, capture_output=True, text=True, check=True)
        full_data = json.loads(full.stdout)
        assert full_data['environment']['H3_PROB_STAGE_POLICY'] == 'full'
        assert full_data['environment']['PYTHONPATH'].split(':')[0] == str(PROJECT / 'optimizations-768p/residency-site')
        env['H3_RUN_DIR'] = str(root / 'invalid')
        env['H3_PROB_STAGE_POLICY'] = 'bad'
        invalid = subprocess.run(['bash', '-c', script, 'check', str(PROJECT / 'scripts/start-v061-sequential.sh')],
                                 env=env, capture_output=True, text=True)
        assert invalid.returncode != 0 and 'must be text or full' in invalid.stderr
        # Exercise the complete stage-release bootstrap under the exact helper condition.
        helper_env = os.environ.copy()
        helper_env.update(H3_PROB_COMPILER_MINIMAL_STARTUP='1', H3_PROB_COMPILER_STARTUP_DIR=str(root / 'helper'))
        helper = '''import sys,json
from pathlib import Path
sys.argv=['/usr/local/Ascend/cann-9.1.0/python/ascendc_gen_tiling_struct_isolate.py']
path=TARGET
exec(compile(Path(path).read_bytes(),path,'exec'),{'__file__':path,'__name__':'__main__'})
assert 'torch' not in sys.modules and 'torch_npu' not in sys.modules
print('helper-skipped')
'''.replace('TARGET', repr(str(PROJECT / 'optimizations-768p/residency-site/sitecustomize.py')))
        skipped = subprocess.run([sys.executable, '-S', '-c', helper], env=helper_env, capture_output=True, text=True, check=True)
        assert 'helper-skipped' in skipped.stdout
        records = list((root / 'helper').glob('*.json'))
        assert records and all(not json.loads(p.read_text())['torch_loaded'] for p in records)
        report = {'passed': True, 'launcher_flags': expected, 'fp16_checks_retained': True,
                  'diagnostics_cleared': True, 'existing_run_dir_rejected': True,
                  'residency_helper_imports_no_torch': True,
                  'full_policy_and_invalid_policy_checked': True, 'model_executed': False,
                  'environment_activation_stubbed': True}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + '\n')
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
