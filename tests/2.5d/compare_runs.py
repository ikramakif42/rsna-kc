import json

def parse_nb(path):
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    oof_auc = None
    test_auc = None
    fold_losses = []
    fold_aucs = []
    per_class = {}
    for cell in nb['cells']:
        for out in cell.get('outputs', []):
            text = ''.join(out.get('text', []))
            for line in text.splitlines():
                if 'Best Val Loss:' in line:
                    parts = line.split('|')
                    loss = float(parts[1].split(':')[1].strip())
                    auc = float(parts[2].split(':')[1].strip())
                    fold_losses.append(loss)
                    fold_aucs.append(auc)
                if 'OVERALL 5-FOLD OOF MACRO' in line:
                    oof_auc = float(line.split(':')[-1].strip())
                if 'Holdout Test Macro ROC-AUC:' in line:
                    test_auc = float(line.split(':')[-1].strip())
                for c in ['ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus', 'Medial OA', 'Lateral OA', 'PF OA', 'Effusion', 'Synovitis', "Baker's", 'Contusion', 'Fracture']:
                    if line.strip().startswith(c):
                        parts = line.strip().split()
                        try:
                            o_auc = float(parts[-3])
                            t_auc = float(parts[-1])
                            per_class[c] = (o_auc, t_auc)
                        except:
                            pass
    return oof_auc, test_auc, fold_losses, fold_aucs, per_class

c_gap = parse_nb('tests/2.5d/rsna-tests.ipynb')
c_max = parse_nb('tests/2.5d/temp-res.ipynb')
c_both = parse_nb('tests/2.5d/gap+maxp.ipynb')

print('=== 5-Fold OOF Macro AUC ===')
print(f'GAP:         {c_gap[0]:.4f}')
print(f'Maxpool:     {c_max[0]:.4f}')
print(f'GAP+Maxpool: {c_both[0]:.4f}')

print('\n=== Holdout Test Macro AUC ===')
print(f'GAP:         {c_gap[1]:.4f}')
print(f'Maxpool:     {c_max[1]:.4f}')
print(f'GAP+Maxpool: {c_both[1]:.4f}')

print('\n=== Fold Validation Losses ===')
print('GAP:        ', c_gap[2])
print('Maxpool:    ', c_max[2])
print('GAP+Maxpool:', c_both[2])

print('\n=== Fold Validation AUCs ===')
print('GAP:        ', c_gap[3])
print('Maxpool:    ', c_max[3])
print('GAP+Maxpool:', c_both[3])

print('\n=== Per-Class OOF Comparison ===')
print(f'{"Pathology":<18} {"GAP":<8} {"Maxpool":<8} {"GAP+Max":<8} {"Winner":<8}')
for c in ['ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus', 'Medial OA', 'Lateral OA', 'PF OA', 'Effusion', 'Synovitis', "Baker's", "Contusion", "Fracture"]:
    g = c_gap[4].get(c, (0, 0))[0]
    m = c_max[4].get(c, (0, 0))[0]
    b = c_both[4].get(c, (0, 0))[0]
    winner = 'GAP+Max' if (b >= g and b >= m) else ('Maxpool' if m >= g else 'GAP')
    print(f'{c:<18} {g:<8.4f} {m:<8.4f} {b:<8.4f} {winner:<8}')

print('\n=== Per-Class Test Comparison ===')
print(f'{"Pathology":<18} {"GAP":<8} {"Maxpool":<8} {"GAP+Max":<8} {"Winner":<8}')
for c in ['ACL', 'MCL', 'Medial Meniscus', 'Lateral Meniscus', 'Medial OA', 'Lateral OA', 'PF OA', 'Effusion', 'Synovitis', "Baker's", "Contusion", "Fracture"]:
    g = c_gap[4].get(c, (0, 0))[1]
    m = c_max[4].get(c, (0, 0))[1]
    b = c_both[4].get(c, (0, 0))[1]
    winner = 'GAP+Max' if (b >= g and b >= m) else ('Maxpool' if m >= g else 'GAP')
    print(f'{c:<18} {g:<8.4f} {m:<8.4f} {b:<8.4f} {winner:<8}')
