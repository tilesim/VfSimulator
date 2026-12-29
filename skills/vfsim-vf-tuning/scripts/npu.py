"""Call a project-provided real-device benchmark and validate paired samples."""
import json
import math
import shutil
from statistics import median
import subprocess

from camodel import write
from screen import digest


class Device:
    def __init__(self, runner, case, out, reference):
        self.runner, self.case, self.reference = runner, case, reference
        self.identity = dict(backend='npu', runner_sha=digest(runner), case_sha=digest(case),
                             reference_sha=digest(reference))
        write(out/'environment.json', self.identity)

    def measure(self, source, wd):
        wd.mkdir()
        kernel = wd/'kernel.cce'
        shutil.copyfile(source, kernel)
        source_sha = digest(kernel)
        cmd = [str(self.runner), '--case', str(self.case), '--source', str(kernel),
               '--reference', str(self.reference), '--out', str(wd)]
        write(wd/'command.json', cmd)
        with (wd/'device.log').open('w') as log:
            subprocess.run(cmd, cwd=wd, stdout=log, stderr=subprocess.STDOUT,
                           check=True, timeout=1800)
        if source_sha != digest(kernel) or digest(self.reference) != self.identity['reference_sha']:
            raise ValueError('Device runner changed a CCE input')
        raw = json.loads((wd/'device.json').read_text())
        if not isinstance(raw, dict) or raw.get('golden_pass') is not True:
            raise ValueError('Device correctness check did not pass')
        context = {k: raw.get(k) for k in ('device', 'workload', 'metric')}
        if not all(isinstance(v, str) and v.strip() for v in context.values()):
            raise ValueError('Missing device, workload or metric')
        if context['metric'] not in ('vf_cycles', 'kernel_us', 'operator_us'):
            raise ValueError('Unsupported device timing scope')
        pairs = raw.get('pairs')
        if not isinstance(pairs, list) or len(pairs) < 3:
            raise ValueError('Expected at least three paired device measurements')
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2 or not all(
                type(x) in (int, float) and math.isfinite(x) and x > 0 for x in pair
            ):
                raise ValueError('Invalid device timing pair')
        ref, current = map(median, zip(*pairs))
        result = dict(source_sha=source_sha, context=context, measured=current, reference=ref,
                      rounds=len(pairs), wins=sum(b < a for a, b in pairs),
                      golden='device runner passed')
        write(wd/'measurement.json', result)
        return result
