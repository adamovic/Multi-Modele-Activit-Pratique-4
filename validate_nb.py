import json

nb = json.load(open(r'c:\Users\PROBOOK2\Documents\Multi-Models-Devoir-4\devoir4_ameliore.ipynb', encoding='utf-8'))
n = len(nb['cells'])
print(f'Valid notebook: {n} cells')
for i, c in enumerate(nb['cells']):
    ctype = c['cell_type']
    src = ''.join(c['source'])[:60].replace('\n', '|')
    print(f'  Cell {i+1:2d}: {ctype:8s} | {src}...')

