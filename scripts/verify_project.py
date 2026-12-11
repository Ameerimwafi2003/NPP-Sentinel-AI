"""Read-only sanity checks for the NPP Sentinel AI repository; no model loading."""
from __future__ import annotations
from pathlib import Path
import json
import csv
import sys

BASE = Path(__file__).resolve().parents[1]
required = [
    'app.py', 'README.md', 'requirements.txt',
    '01_Dataset_Exploration_Documented.ipynb',
    '02_Model_Development_Documented.ipynb',
    '03_Advanced_Model_Experiments_Documented_GPU.ipynb',
    'prepared_data/npp_prepared.csv', 'prepared_data/npp_revised.csv',
    'models/advanced_random_forest.pkl', 'models/advanced_xgboost.pkl',
    'models/advanced_autoencoder.pth',
    'models/advanced_autoencoder_robust_scaler.pkl',
    'models/advanced_feature_names.pkl',
    'models/advanced_autoencoder_metadata.json',
    'results/final_advanced_experiment_summary.csv',
    'docs/NPP_Sentinel_AI_Final_Research_Report.pdf',
]
problems=[]
for name in required:
    if not (BASE/name).is_file():
        problems.append('MISSING: '+name)

for filename in required:
    if filename.endswith('.ipynb') and (BASE/filename).is_file():
        try:
            nb=json.loads((BASE/filename).read_text(encoding='utf8'))
            if not nb.get('cells'):
                problems.append('EMPTY NOTEBOOK: '+filename)
        except Exception as ex:
            problems.append('INVALID NOTEBOOK: '+filename+' '+str(ex))

if (BASE/'prepared_data/npp_revised.csv').is_file():
    with (BASE/'prepared_data/npp_revised.csv').open(newline='',encoding='utf8') as f:
        reader=csv.reader(f)
        header=next(reader)
        if not {'TIME','Scenario','Scenario_ID','Label'}.issubset(header):
            problems.append('Revised dataset is missing required metadata columns')
        n=sum(1 for _ in reader)
        if n!=10339:
            problems.append(f'Expected 10339 revised rows, found {n}')

print('NPP Sentinel AI repository check')
print('-'*36)
if problems:
    for p in problems: print('ERROR:',p)
    sys.exit(1)
print('PASS: Required files, notebook metadata and revised CSV verified.')
print('Note: This does not test deserialization or model predictions.')
