import subprocess
import numpy as np

# lr 3e-3
# imagenet 72.77    beta 0  lr 3e-3
# imagenet 72.68    beta 0.1    lr 3e-3

# ucf101 86.44  beta 0      lr 3e-3
# ucf101 85.75  beta 0.05   lr 3e-3
# ucf101 87.13  beta 0.1    lr 3e-3
# ucf101 86.55  beta 0.2    lr 3e-3
# ucf101 86.25  beta 0.3    lr 3e-3

# ucf101 86.12  beta 0      lr 4e-3
# ucf101 86.31  beta 0.1      lr 4e-3
# ucf101 86.02  beta 0.2      lr 4e-3
# ucf101 86.02  beta 0.3      lr 4e-3

# ucf101 87.42  beta 0      lr 2e-3
# ucf101 87.31  beta 0.005  lr 2e-3
# ucf101 87.23  beta 0.01   lr 2e-3
# ucf101 87.13  beta 0.05   lr 2e-3
# ucf101 87.02  beta 0.1    lr 2e-3

# ucf101 86.31  beta 0      lr 1e-3
# ucf101 85.88  beta 0.1      lr 1e-3


# flowers 97.48 beta 0  lr 3e-3
# flowers 97.65 beta 0.1    lr 3e-3

layers = ['top_1', 'top_2', 'top_3', 'top_4', 'last']

for beta in np.arange(0, 0.035, 0.005):
    for lr in np.arange(2e-3, 5e-3, 1e-3):

        print('python 1.py --beta {} --lr {}'.format(beta, lr))
        subprocess.run(['python', 'main.py', '--beta', str(beta), '--lr', str(lr)])