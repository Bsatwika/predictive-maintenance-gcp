import os, subprocess
os.makedirs('data', exist_ok=True)
subprocess.run(['kaggle','datasets','download','-d','behrad3d/nasa-cmaps','-p','data'], check=False)
print('If Kaggle is configured, dataset zip is in ./data')
