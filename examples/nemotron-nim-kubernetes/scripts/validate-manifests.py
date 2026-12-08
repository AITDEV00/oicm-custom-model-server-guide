#!/usr/bin/env python3
"""Check safety-critical scaffold invariants. Requires PyYAML; not a K8s API validator."""
from pathlib import Path
import sys

try:
    import yaml
except ImportError:
    sys.exit('Install PyYAML to run the local check: python3 -m pip install PyYAML')

root = Path(__file__).resolve().parents[1]
base = root / 'k8s' / 'base'

def read(name):
    with (base / name).open(encoding='utf-8') as stream:
        return yaml.safe_load(stream)

deployment = read('deployment.yaml')
service = read('service.yaml')
kustomization = read('kustomization.yaml')
pod = deployment['spec']['template']['spec']
checks = []

def check(condition, label):
    checks.append((bool(condition), label))

security = pod['securityContext']
check(deployment['spec']['replicas'] == 1, 'one replica')
check(deployment['spec']['strategy']['type'] == 'Recreate', 'single-GPU-safe rollout')
check(security['runAsUser'] == 10000 and security['runAsGroup'] == 10000,
      'UID and GID 10000')
check(security['fsGroup'] == 10000 and security['runAsNonRoot'] is True,
      'non-root with fsGroup 10000')
check(pod.get('automountServiceAccountToken') is False, 'service-account token not mounted')
check(security.get('seccompProfile', {}).get('type') == 'RuntimeDefault', 'runtime seccomp')

containers = pod['initContainers'] + pod['containers']
for container in containers:
    sec = container['securityContext']
    check(sec.get('readOnlyRootFilesystem') is True, f"{container['name']}: read-only root")
    check(sec.get('allowPrivilegeEscalation') is False, f"{container['name']}: no privilege escalation")
    check('ALL' in sec.get('capabilities', {}).get('drop', []), f"{container['name']}: capabilities dropped")
    for mount in container.get('volumeMounts', []):
        if not mount.get('readOnly', False):
            path = mount['mountPath']
            check(path == '/tmp' or path.startswith('/tmp/'),
                  f"{container['name']}: writable volume is under /tmp: {path}")

app = pod['containers'][0]
env = {item['name']: item for item in app['env']}
check(app['resources']['limits'].get('nvidia.com/gpu') == '1', 'one GPU limit')
check(env['NIM_TAGS_SELECTOR']['value'] == 'precision=fp8,concurrency=high', 'FP8 high preset')
check(env['NGC_API_KEY']['valueFrom']['secretKeyRef'] == {'name': 'nim-ngc-key', 'key': 'NGC_API_KEY'},
      'NGC key comes from expected Secret')
for name in ('HOME', 'TMPDIR', 'NIM_CACHE_PATH', 'NIM_WORKSPACE', 'NIM_WRITABLE_ROOT',
             'XDG_CACHE_HOME', 'HF_HOME', 'VLLM_CACHE_ROOT', 'TRITON_CACHE_DIR',
             'TORCHINDUCTOR_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'CUDA_CACHE_PATH'):
    value = env[name]['value']
    check(value == '/tmp' or value.startswith('/tmp/'), f'{name} points under /tmp')
for probe, path in (('startupProbe', '/v1/health/ready'),
                    ('readinessProbe', '/v1/health/ready'),
                    ('livenessProbe', '/v1/health/live')):
    check(app[probe]['httpGet']['path'] == path, f'{probe} path')
check(service['spec']['selector'] == deployment['spec']['selector']['matchLabels'], 'Service selector')
check(kustomization['namespace'] == 'nemotron-asr', 'expected namespace')

persistent = root / 'k8s' / 'persistent'
overlay = {}
for file in persistent.glob('*.yaml'):
    with file.open(encoding='utf-8') as stream:
        overlay[file.name] = yaml.safe_load(stream)
        check(overlay[file.name] is not None, f'valid YAML: {file.name}')

pvc = overlay['pvc.yaml']
cache_patch = overlay['cache-patch.yaml']['spec']['template']['spec']
check(pvc['spec']['accessModes'] == ['ReadWriteOnce'], 'persistent cache is ReadWriteOnce')
check(cache_patch['volumes'][0]['persistentVolumeClaim']['claimName'] == pvc['metadata']['name'],
      'persistent patch uses declared PVC')
for group in ('initContainers', 'containers'):
    for mount in cache_patch[group][0]['volumeMounts']:
        check(mount['mountPath'].startswith('/tmp/'), f'persistent {group}: cache is under /tmp')

failed = [label for ok, label in checks if not ok]
for ok, label in checks:
    print(('PASS' if ok else 'FAIL') + ' ' + label)
if failed:
    sys.exit(1)
print(f'{len(checks)} scaffold checks passed. No image or GPU runtime was tested.')
