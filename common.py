"""Building blocks: simplex projection, wireless channel, model, clients (User) and server."""
import copy
import random

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.models import Model


def set_seed(seed):
    """Fix every source of randomness, so that a run can be repeated."""
    random.seed(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)


# ----------------------------------------------------------------------------
# Robust weights (lambda)
# ----------------------------------------------------------------------------
def euclidean_proj_simplex_t(v, s=1):
    """Map v towards the simplex {w >= 0, sum(w) = s} by shifting and clipping.

    Adapted from the sorting-based projection of Duchi et al. (ICML 2008) and
    Blondel et al. (ICPR 2014).

    Note: this is the version used for the paper. The values are processed in
    ascending order, so when some entries are clipped to zero the result can sum
    to slightly more than s. The client sampling probabilities are normalized
    afterwards in train.py, so they always sum to one.
    """
    v = tf.convert_to_tensor(v)
    assert s > 0, "Radius s must be strictly positive (%d <= 0)" % s
    n = tf.size(v)

    # Already on the simplex: nothing to do
    if tf.reduce_sum(v) == s and tf.reduce_all(v >= 0):
        return v

    u = tf.sort(v, direction='ASCENDING')
    cssv = tf.cumsum(u)
    rho_values = tf.where(u * tf.range(1, n + 1, dtype=tf.double) > (cssv - s))

    if len(rho_values) == 0:
        rho = 0.0
    else:
        rho = tf.squeeze(rho_values[-1])
    rho = tf.cast(rho, tf.double)

    theta = (cssv[tf.cast(rho, tf.int32)] - s) / (rho + 1.0)
    return tf.nn.relu(v - theta)


# ----------------------------------------------------------------------------
# Wireless channel
# ----------------------------------------------------------------------------
def generate_rayleigh_fading_channel(size=1, scale=1.41428):
    """Draw one channel gain |h| from a Rayleigh distribution."""
    H = np.random.rayleigh(scale, size)
    H = np.round(H, 5).item()
    assert H != 0
    return H


def generate_equivalent_channel(size=1, scale=1.41428, subcarriers=1):
    """Effective channel over all subcarriers, following Eq. (6) of the paper.

    The factor 1/Nsc is not included, which makes no difference for the single
    subcarrier used in the experiments.
    """
    HH = [1 / (generate_rayleigh_fading_channel(size=size, scale=scale) ** 2) for i in range(subcarriers)]
    return sum(HH) ** (-0.5)


# ----------------------------------------------------------------------------
# Loss, accuracy, mini-batches and model
# ----------------------------------------------------------------------------
def cross_entropy(y_pred, y_true):
    return tf.reduce_mean(tf.keras.losses.categorical_crossentropy(y_true, y_pred, from_logits=False))


def accuracy(y_pred, y_true):
    correct_prediction = tf.equal(tf.argmax(y_true, axis=1), tf.argmax(y_pred, axis=1))
    return tf.reduce_mean(tf.cast(correct_prediction, tf.float32), axis=0)


def get_mini_batch(X, Y, mb_size):
    """Shuffle the local data and return the first mb_size samples."""
    perm = list(np.random.permutation(X.shape[0]))
    X_r = tf.convert_to_tensor(X[perm, :][0:mb_size, :], dtype=np.float32)
    Y_r = tf.convert_to_tensor(Y[perm, :][0:mb_size, :], dtype=np.float32)
    return X_r, Y_r


def Logistic(shape, num_classes):
    """Logistic regression: 784 x 10 weights + 10 biases = 7850 parameters."""
    input = Input(shape=shape)
    predictions = Dense(num_classes, activation='softmax',
                        kernel_initializer=keras.initializers.Ones(),
                        bias_initializer=keras.initializers.Zeros())(input)
    return Model(inputs=input, outputs=predictions)


# ----------------------------------------------------------------------------
# Clients and server
# ----------------------------------------------------------------------------
class User:
    """One client: local data, local model and current channel."""

    def __init__(self, id, model, training_settings):
        self.id = id
        self.model = model
        self.batch_size = training_settings['batchsize']
        self.optimizer = training_settings['optimizer']()
        self.loss_fn = training_settings['loss_fn']
        self.accuracy_metric = training_settings['accuracy']
        self.local_iters = training_settings['local_iters']

        self.x_train = None
        self.y_train = None
        self.batch = None
        self.dd = set()     # labels held by this client

        self.channel = 0    # effective channel in the current round
        self.Ent = 0        # energy needed to upload in the current round
        self.Ant = 0        # 1 if the client uploads in the current round

    def update_batch(self):
        self.batch = get_mini_batch(self.x_train, self.y_train, self.batch_size)

    def get_weights(self):
        return self.model.get_weights()

    def set_weights(self, model_params):
        self.model.set_weights(model_params)

    def local_train(self, eta_x):
        """Local SGD steps with learning rate eta_x."""
        self.optimizer.learning_rate.assign(eta_x)
        for local_iter in range(self.local_iters):
            self.update_batch()
            with tf.GradientTape() as tape:
                preds = self.model(self.batch[0])
                loss = self.loss_fn(preds, self.batch[1])
            grads = tape.gradient(loss, self.model.trainable_variables)
            self.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))

    def dataset_accuracy(self, test_data):
        x_test, y_test = test_data
        return self.accuracy_metric(self.model(x_test), y_test)


class Server:
    """Parameter server: global model and robust client weights lambda."""

    def __init__(self, model, training_settings):
        self.model = model
        self.lambdas = np.ones(training_settings["no_users"]) / training_settings["no_users"]

    def get_weights(self):
        return self.model.get_weights()

    def set_weights(self, model_params):
        self.model.set_weights(model_params)

    def project_lambdas(self):
        lambdas = euclidean_proj_simplex_t(np.array(copy.deepcopy(self.lambdas))).numpy()
        lambdas[lambdas < 1e-5] = 1e-5      # every client keeps a small chance of being sampled
        self.lambdas = lambdas
