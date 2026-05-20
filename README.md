using the idea of intrinsic dimension, this repo is about generating the weights for a large matrix and only having a subset of the matrix in memory for training in a language model. uses wiki-103 dataset.

feedforward weights probably need higher density, I do wonder if the weights need to positioned properly to make sure that each dimension of input data gets enough parameters to adjust, but in standard neural
nets for each pair of inputs there are two  trainable parameters. I feel like you only need one per pair to create one signal for that pair
