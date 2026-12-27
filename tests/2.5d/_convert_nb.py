import json

with open('tests/2.5d/enb0_benchmark.py', 'r', encoding='utf-8') as f:
    code = f.read()

blocks = code.split('# %%')
cells = []

for block in blocks:
    b = block.strip()
    if not b:
        continue
    if b.startswith('[markdown]'):
        lines = b[len('[markdown]'):].strip().split('\n')
        md_lines = []
        for line in lines:
            if line.startswith('# '):
                md_lines.append(line[2:] + '\n')
            elif line.startswith('#'):
                md_lines.append(line[1:] + '\n')
            else:
                md_lines.append(line + '\n')
        if md_lines:
            md_lines[-1] = md_lines[-1].rstrip('\n')
        cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': md_lines})
    else:
        code_lines = [l + '\n' for l in b.split('\n')]
        if code_lines:
            code_lines[-1] = code_lines[-1].rstrip('\n')
        cells.append({'cell_type': 'code', 'execution_count': None, 'metadata': {}, 'outputs': [], 'source': code_lines})

nb = {
    'cells': cells,
    'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.10.0'}
    },
    'nbformat': 4,
    'nbformat_minor': 5
}

with open('tests/2.5d/enb0_benchmark.ipynb', 'w', encoding='utf-8') as f:
    json.dump(nb, f, indent=1)

print(f'Regenerated enb0_benchmark.ipynb with {len(cells)} cells.')
