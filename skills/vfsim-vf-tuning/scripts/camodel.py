"""A5 CANN CAModel adapter for one VF in a single-block, GM-pointer kernel."""
import json
import os
import platform
import re
import shutil
import subprocess
from collections import Counter
from pathlib import Path

from measure import camodel
from screen import digest

HOST = Path(__file__).resolve().parents[1]/'assets/host.cpp'


def write(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def topology(directory):
    """Observed register indices in this execution, not static allocation."""
    path = directory/'core0.veccore0.rvec.simd.IDU.DISP.dump'
    if not path.is_file():
        return {}
    counts = Counter()
    regs = {'V': set(), 'P': set()}
    with path.open(errors='replace') as f:
        for line in f:
            op = re.search(r'instr_name (\w+)', line)
            if op:
                counts[op[1]] += 1
            for kind, indices in re.findall(r'([VP])REGS:((?:\[v_idx=\d+\])+)', line):
                regs[kind].update(map(int, re.findall(r'\d+', indices)))
    return dict(dynamic_ops=counts, observed_registers={k: sorted(v) for k, v in regs.items()})


class Model:
    def __init__(self, root, case, out):
        self.case = json.loads(case.read_text())
        self.kernel = self.case['kernel']
        self.files = [(case.parent/i, case.parent/g) for i, g in self.case['buffers']]
        if not self.files or any(not i.stat().st_size or i.stat().st_size != g.stat().st_size
                                 for i, g in self.files):
            raise ValueError('Specify [initial, golden] with equal positive sizes for every GM pointer')
        root = root.resolve()
        target = self.case.get('soc', 'Ascend950PR_9599')
        self.arch = self.case.get('arch', 'dav-c310-vec')
        self.flags = self.case.get('ccec_flags', ['--cce-simd-vf-fusion=false'])
        host = root/(platform.machine()+'-linux')
        sim = next((p/'simulator'/target/'lib' for p in [root/'tools', root, host]
                    if (p/'simulator'/target/'lib/libruntime_camodel.so').is_file()), None)
        if not sim:
            raise FileNotFoundError(f'CAModel runtime missing for {target} under {root}')
        def tool(name):
            for prefix in (root, host):
                path = prefix/'bin'/name
                if path.is_file():
                    return str(path)
            raise FileNotFoundError(f'Missing CANN tool {name} in {root}')
        self.compiler, self.linker = tool('ccec'), tool('ld.lld')
        inc = [host/'include', root/'include', host/'include/experiment/msprof',
               host/'include/experiment/msprof/toolchain', host/'pkg_inc/profiling',
               host/'pkg_inc', host/'pkg_inc/runtime']
        libs = [sim, root/'lib64', host/'lib64', host/'devlib', host/'devlib/device',
                host/'lib64/device/lib64']
        self.env = dict(os.environ, ASCEND_TOOLKIT_HOME=str(root), ACL_PATH=str(root),
                        NPU_TYPE=target,
                        LD_LIBRARY_PATH=':'.join([str(p) for p in libs]+
                                                list(filter(None, [os.getenv('LD_LIBRARY_PATH')]))))
        # Isolate simulator runtime from a pre-sourced device toolkit.
        for var in ('ASCEND_HOME_PATH', 'ASCEND_WORK_PATH', 'ASCEND_CACHE_PATH'):
            self.env.pop(var, None)
        self.host = out/'host'
        self.identity = dict(case_sha=digest(case), buffers=[[digest(i), digest(g)] for i,g in self.files],
                             host_sha=digest(HOST), cann=str(root), soc=target, arch=self.arch,
                             flags=self.flags, compiler=digest(Path(self.compiler)),
                             runtime=digest(sim/'libruntime_camodel.so'))
        write(out/'environment.json', self.identity)
        self.run([tool('bisheng'), '-std=c++17', '-O2', str(HOST), '-o', str(self.host),
                  '-Wl,--allow-shlib-undefined', *['-I'+str(p) for p in inc],
                  *['-L'+str(p) for p in libs[:3]], '-lruntime_camodel', '-lstdc++', '-lascendcl',
                  '-lm', '-ltiling_api', '-lplatform', '-lc_sec', '-ldl', '-lnnopbase'],
                 out, 'host_build')

    def run(self, cmd, wd, stage):
        write(wd/(stage+'.json'), cmd)
        with (wd/(stage+'.log')).open('w') as stream:
            env = dict(self.env, ASCEND_PROCESS_LOG_PATH=str(wd/'logs'))
            if stage != 'camodel':
                env['TMPDIR'] = str(wd)
            subprocess.run(cmd, cwd=wd, env=env, stdout=stream, stderr=subprocess.STDOUT,
                           timeout=600, check=True)

    def measure(self, source, wd):
        wd.mkdir()
        shutil.copyfile(source, wd/'kernel.cce')
        self.run([self.compiler, '-g', '-std=c++17', '-c', '-O2', 'kernel.cce', '-o', 'aiv.o',
                  '--cce-aicore-arch='+self.arch, '--cce-aicore-only', *self.flags], wd, 'compile')
        self.run([self.linker, '-Ttext=0', 'aiv.o', '-static', '-o', 'kernel.o'], wd, 'link')
        self.run([str(self.host), 'kernel.o', self.kernel, *[str(i) for i,_ in self.files]],
                 wd, 'camodel')
        for j, (_, golden) in enumerate(self.files):
            got, want = (wd/f'actual{j}.bin').read_bytes(), golden.read_bytes()
            if got != want:
                first = next((i for i,(a,b) in enumerate(zip(got,want)) if a!=b), min(len(got),len(want)))
                raise ValueError(f'GM argument {j} fails exact golden at byte {first}')
        timing = camodel(wd, 'core0.veccore0', None, None)
        result = dict(source_sha=digest(wd/'kernel.cce'), golden='bitwise pass',
                      cycles=timing['span_cycles'], timing=timing, **topology(wd))
        write(wd/'measurement.json', result)
        return result
