import evaluate77 as e
import numpy as np
x=e.transform(e.feature_set('test',77),'76')
np.savez(e.base/'search78/testprior.npz',features=x)
