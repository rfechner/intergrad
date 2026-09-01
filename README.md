# Intermediate gradients of computations in JAX

Large computation is laid out as a directed graph of primitive computations. `jax.grad` gives us the derivative w.r.t. the first argument of the function. However, what if we would like intermediate computational results, perhaps post-relu activations and pre-relu gradients of a models feed-forward layer? 

JAX NN-libraries like `nnx` [[1]](https://flax-linen.readthedocs.io/en/latest/guides/model_inspection/extracting_intermediates.html) implement their versions of this functionality, the purpose of this didactic implementation is to be transparent.

### Usage

```python
from intergrad import intergrad

def forward(x : jnp.ndarray, weights : Sequence[jnp.ndarray]):
    for w in weights[:-1]:
        x = w @ x
        x = jax.nn.relu(x)
    
    x = weights[-1] @ x
    x = jax.nn.log_softmax(x)
    return x

def nll(x, y, weights):
    return -(forward(x, weights) * y).sum()

x, y = load_data()
# default: collect post-relu activations, pre-relu gradients
acts, grads = intergrad(nll)(x, y, weights)

# custom tags. Collect activations and gradients at a primitive of your choice.
act_tag, grad_tag = ...
acts, grads = intergrad(nll, act_tag=act_tag, grad_tag=grad_tag)(x, y, weights)
``` 

### Disclaimer

Initially developed as a crude way to get KFAC inputs, i.e. intermediate activations and gradients from arbitrary neural networks. LLMs used to find bugs.
