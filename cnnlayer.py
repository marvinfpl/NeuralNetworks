import numpy as np

class Conv2D():
    def __init__(self, in_channel, out_channel, kernel_size, stride, padding):
        self.in_channel = in_channel
        self.out_channel = out_channel
        self.kernel = kernel_size
        self.stride = stride
        self.padding = padding
        self.X_pad = None

        self.weights = np.random.uniform(size=(out_channel, in_channel, kernel_size[0], kernel_size[1]))
        self.biases = np.zeros((out_channel))

        self.dweights = np.zeros_like(self.weights)
        self.dbiases = np.zeros_like(self.biases)

        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, X):
        self.input = X
        N, C, H, W = X.shape
        kh, kw = self.kernel_size
        if self.padding > 0:
            X_pad = np.pad(X, ((0,0), (0,0), (self.padding, self.padding), (self.padding, self.padding)), mode="constant")
        else:   
            X_pad = X
        self.X_pad = X_pad
        hp, wp = X_pad.shape[2], X_pad.shape[3]
        out_h = (hp - kh) // self.stride + 1
        out_w = (wp - kw) // self.stride + 1

        out = np.zeros((N, self.out_channel, out_h, out_w))
        for n in range(N):
            for oc in range(self.out_channel):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        w_start = j * self.stride
                        patch = X_pad[n, :, h_start:h_start+self.kh, w_start:w_start+self.kw]
                        out[n, oc, i, j] = np.sum(patch * self.weights[oc]) + self.biases
        self.output = out

    def backward(self, dvalues):
        N, C, H, W = self.input.shape
        _, _, out_h, out_w = dvalues.shape
        kh, kw = self.kernel_size
        self.dweights.fill(0.0)
        self.dbiases.fill(0.0)
        dX_pad = np.zeros_like(self.X_pad)
        for n in range(N):
            for oc in range(self.out_channel):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        w_start = j * self.stride
                        patch = self.X_pad[n, :, h_start:h_start+kh, w_start:w_start+kw]
                        grad = dvalues[n, oc, i, j]
                        self.dweights[oc] = self.dweights[oc] + grad * patch
                        self.dbiases[oc] = self.dbiases[oc] + grad
                        dX_pad[n, :, h_start:h_start+kh, w_start:w_start+kw] += grad * self.weights[oc]
        if self.padding > 0:
            self.dinput = dX_pad[:, :, self.padding:-self.padding, self.padding:-self.padding]
        else:
            self.dinput = dX_pad

class MaxPool2D():
    def __init__(self, pool_size=2, stride=2):
        self.pool_size = pool_size
        self.stride = stride

        self.input = None
        self.output = None
        self.dinput = None

    def forward(self, X):
        self.input = X
        N, C, H, W = X.shape
        ph, pw = self.pool_size
        out_h, out_w = (H - ph) // self.stride + 1, (W - pw) // self.stride + 1
        out = np.zeros((N, C, out_h, out_w))
        self.max_mask = np.zeros_like(X, dtype=bool)
        for n in range(N):
            for c in range(C):
                for i in range(out_h):
                    for j in range(out_w):
                        h_start = i * self.stride
                        w_start = j * self.stride
                        patch = X[n, :, h_start:h_start+ph, w_start:w_start+pw]
                        idx = np.unravel_index(np.argmax(patch), patch.shape)
                        out[n, c, i, j] = patch[idx]
                        self.max_mask[n, c, h_start+idx[0], w_start+idx[1]] = True
        self.output = out
        return out

    def backward(self, input):
        pass