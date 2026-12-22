import sys, glob, torch, numpy as np
sys.path.insert(0, '/home/ubuntu/code')
from dev.student.model import load_student
from dev.student.train import validate
m = load_student(sys.argv[1], 'cuda')
fs = sorted(glob.glob('/home/ubuntu/d2/PHerc0814/*.npz'))[:8]
print('train 0814', validate(m, fs, torch.device('cuda'), 128, 8))
fs = sorted(glob.glob('/home/ubuntu/d2/PHerc0139/*.npz'))[:8]
print('train 0139', validate(m, fs, torch.device('cuda'), 128, 8))
