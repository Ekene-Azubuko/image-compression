"""New NumPy reconstruction of the documented eight-pixel mathematics and block algorithm."""
import numpy as np
from pathlib import Path
import json
P=np.array([[1,1,1,0,1,0,0,0],[1,1,1,0,-1,0,0,0],[1,1,-1,0,0,1,0,0],[1,1,-1,0,0,-1,0,0],[1,-1,0,1,0,0,1,0],[1,-1,0,1,0,0,-1,0],[1,-1,0,-1,0,0,0,1],[1,-1,0,-1,0,0,0,-1]],float)
D=np.diag([8,8,4,4,2,2,2,2]);Q=np.linalg.inv(D)@P.T
assert np.array_equal(P.T@P,D) and np.allclose(P@Q,np.eye(8))
x=np.array([27,149,8,161,230,54,202,5]);c=Q@x
assert np.array_equal(P@c,x)
def transform(image,threshold):
    """Documented horizontal eight-pixel block transform; floating-point output, no quantization."""
    out=np.zeros_like(image,dtype=float)
    for row in range(image.shape[0]):
        for col in range(0,image.shape[1],8):
            coeff=Q@image[row,col:col+8]
            coeff[abs(coeff)<threshold]=0
            out[row,col:col+8]=P@coeff
    return out
results={str(e):transform(x.reshape(1,8),e).tolist()[0] for e in [20,30,60,65,90,100]}
Path(__file__).with_name('verification.json').write_text(json.dumps({'coefficients':c.tolist(),'reconstructions':results},indent=2))
print(results)
