"""Count static instructions for the names seen in the launch trace."""
from collections import Counter, defaultdict
from pathlib import Path
import re
import subprocess


def inspect(lines, wanted):
    counts = defaultdict(Counter)
    trace = defaultdict(list)
    name = None
    for line in lines:
        if 'Function : ' in line:
            name = line.split('Function : ')[1].strip()
            if not wanted(name):
                name = None
        if not name:
            continue
        match = re.search(r'/\*[\da-f]+\*/\s+(?:@!?[UPT0-9]+\s+)?([A-Z][\w.]+)',line)
        if not match:
            continue
        op = match.group(1)
        counts[name][op] += 1
        if op.startswith(('UTMA','UTCHMMA','LDT','STG','BAR.','UTCATOMS','UTCBAR','STS','SYNCS.','LDGSTS','LDG.')):
            trace[name].append(op.split('.')[0])
    for name, hist in counts.items():
        ops = ' '.join(f'{op}={num}' for op,num in sorted(hist.items())
                       if op.startswith(('UT','LDT','ST','BAR','LDG','ELECT','SYNCS','ATOM','RED','FENCE','WARPSYNC','BRA','LDS')))
        print(name,sum(hist.values()),ops)
        print('prefix',*trace[name][:36])
    return set(counts)


if __name__ == '__main__':
    names = {s.split()[-1] for s in Path('launch.log').read_text().splitlines() if s.startswith('grid')}
    found = set()
    for cubin in Path('.').glob('mod-*.cubin'):
        data = cubin.read_bytes()
        subset = [s for s in names-found if s.encode() in data]
        if not subset:
            continue
        with subprocess.Popen(['cuobjdump','-sass','-fun',','.join(subset),str(cubin)],
                              stdout=subprocess.PIPE,text=True) as proc:
            found.update(inspect(proc.stdout,subset.__contains__))
        if proc.returncode:
            raise SystemExit(proc.returncode)
    print('matched',len(found),'of',len(names),'missing',sorted(names-found))
    if not names or found!=names:
        raise SystemExit("incomplete cuBLASLt disassembly")
    for file in ['k36/current.sass','k34/tiles.sass','k36/test.sass']:
        path = Path('/root/runs')/file
        if path.exists():
            with path.open() as lines:
                inspect(lines,lambda name: name.startswith(('_ZN3k344slim','_ZN3k336linear','_ZN3k337overlap','_ZN3k366stream','_ZN3k324ringILi128ELi128ELb1')))
