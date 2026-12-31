from pretrain_architecture_stochastic_lift_20261231 import *
x=np.array([(1<<63)-2],np.int64);assert safe_add_nonnegative(x,np.array([1],np.int64))[0]==(1<<63)-1
try:safe_add_nonnegative(x,np.array([2],np.int64));raise AssertionError('overflow not rejected')
except OverflowError:pass
try:safe_add_nonnegative(x,np.array([-1],np.int64));raise AssertionError('negative not rejected')
except OverflowError:pass
print('3 overflow controls PASS')