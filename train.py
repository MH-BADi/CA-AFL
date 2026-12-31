"""Train FedAvg, AFL or CA-AFL on Fashion-MNIST with over-the-air uploads.

Examples:
    python train.py --method ca_afl --C 8
    python train.py --method afl
    python train.py --method fedavg --reps 1 --R 5      # quick test
"""
import argparse
import json
import os
import platform
import random
import time

import numpy as np
import tensorflow as tf
from tensorflow import keras

from common import (Logistic, Server, User, accuracy, cross_entropy,
                    generate_equivalent_channel, set_seed)

parser = argparse.ArgumentParser(description='CA-AFL experiments')
parser.add_argument('--method', default='ca_afl', choices=['fedavg', 'afl', 'ca_afl'])
parser.add_argument('--C', type=float, default=8, help='energy-conservation factor (ca_afl only)')
parser.add_argument('--reps', type=int, default=5, help='number of independent runs')
parser.add_argument('--seed', type=int, default=1, help='seed of the first run; run i uses seed + i')
parser.add_argument('--R', type=int, default=500, help='communication rounds')
parser.add_argument('--tao', type=int, default=1, help='local iterations per round')
parser.add_argument('--N', type=int, default=100, help='number of clients')
parser.add_argument('--K', type=int, default=40, help='clients sampled in each round')
parser.add_argument('--Nsc', type=int, default=1, help='number of subcarriers')
parser.add_argument('--lr', type=float, default=0.1, help='descent step size')
parser.add_argument('--ascent_rate', type=float, default=8e-3, help='ascent step size')
parser.add_argument('--geom_decay', type=float, default=0.98, help='learning rate decay every 10 iterations')
parser.add_argument('--batchsize', type=int, default=50)
parser.add_argument('--coh', type=int, default=1, help='channel coherence time in rounds')
parser.add_argument('--out', default='results', help='output folder')
args = parser.parse_args()

R, N, K, tao = args.R, args.N, args.K, args.tao
CO = args.C if args.method == 'ca_afl' else 0      # with C = 0, CA-AFL becomes AFL
robust = args.method != 'fedavg'

no_classes = 10
assert N % no_classes == 0
division_class = N // no_classes    # number of shards of each class (one shard per client)

scale = 1.41428             # Rayleigh scale, so E|h|^2 = 4
h2min = 0.05 ** 2           # clients with a weaker channel do not transmit
M, tau, psi = 7850, 1e-3, 0.5e-3    # model size, symbol period (s), scaling factor (W)

training_settings = {'batchsize': args.batchsize, 'optimizer': keras.optimizers.SGD,
                     'loss_fn': cross_entropy, 'accuracy': accuracy,
                     'local_iters': tao, 'no_users': N}

# ----------------------------------------------------------------------------
# Data: sort by label, split into N shards
# ----------------------------------------------------------------------------
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
x_train = (x_train / 255).reshape((x_train.shape[0], -1))
x_test = (x_test / 255).reshape((x_test.shape[0], -1))
x_shape = x_train.shape[1:]

train_X = np.vstack([np.split(x_train[y_train == i], division_class) for i in range(no_classes)])
train_Y = np.vstack([np.split(y_train[y_train == i], division_class) for i in range(no_classes)])
train_Y = [tf.one_hot(train_Y[i], depth=no_classes).numpy() for i in range(N)]
test_X = [x_test[y_test == i] for i in range(no_classes)]
test_Y = [tf.one_hot(y_test[y_test == i], depth=no_classes).numpy() for i in range(no_classes)]

name = args.method if args.method != 'ca_afl' else f'ca_afl_C{args.C:g}'
folder = os.path.join(args.out, name)
os.makedirs(folder, exist_ok=True)
with open(os.path.join(folder, 'config.json'), 'w') as f:
    json.dump({**vars(args), 'python': platform.python_version(),
               'tensorflow': tf.__version__, 'numpy': np.__version__}, f, indent=2)

for rep in range(args.reps):
    set_seed(args.seed + rep)
    start = time.time()

    server = Server(model=Logistic(x_shape, no_classes), training_settings=training_settings)
    users = [User(i, model=Logistic(x_shape, no_classes), training_settings=training_settings)
             for i in range(N)]

    # Give each client one random shard, so each client only sees one class
    for user, a in zip(users, random.sample(range(N), N)):
        user.x_train = train_X[a]
        user.y_train = train_Y[a]
        user.dd = {a // division_class}
        user.set_weights(server.get_weights())

    avg_acc, worst_acc, std_acc, energy = np.zeros(R), np.zeros(R), np.zeros(R), np.zeros(R)

    for r in range(R):
        lrt = args.lr * args.geom_decay ** ((r * tao) / 10)

        # Channel and upload energy of each client
        for user in users:
            user.Ant = 0
            if r % args.coh == 0:
                user.channel = generate_equivalent_channel(scale=scale, subcarriers=args.Nsc)
            user.Ent = 1 / (user.channel ** 2)

        # Client selection
        if robust:      # Eq. (9): rho_i is proportional to lambda_i * |h_i|^C
            P = np.array([server.lambdas[user.id] * (user.channel ** CO) for user in users])
            P = P / np.sum(P)
            indices = np.random.choice(range(0, N), K, replace=False, p=P)
            sampled_users = [users[i] for i in indices]
        else:           # FedAvg: uniform
            sampled_users = random.sample(users, K)

        for user in sampled_users:
            user.Ant = 1 if user.channel ** 2 >= h2min else 0

        # Descent step: local training, then averaging at the server
        for user in sampled_users:
            user.local_train(lrt)
        # (FedAvg averages all sampled clients, whatever their channel)
        weights = [user.get_weights() for user in sampled_users if user.Ant == 1 or not robust]
        server.set_weights([np.average(layer, axis=0) for layer in zip(*weights)])

        # Broadcast, then test each client on the test images of its own class
        test_accuracy = []
        for user in users:
            user.set_weights(server.get_weights())
            xtest = np.vstack([test_X[e] for e in user.dd])
            ytest = np.vstack([test_Y[e] for e in user.dd])
            test_accuracy.append(float(user.dataset_accuracy((xtest, ytest))))

        # Ascent step: K uniformly sampled clients report their batch error rate
        if robust:
            for user in random.sample(users, k=K):
                user.update_batch()
                preds = user.model(user.batch[0])
                loss = np.mean(np.argmax(user.batch[1], axis=1) != np.argmax(preds, axis=1))
                server.lambdas[user.id] = server.lambdas[user.id] + N * args.ascent_rate * loss / K
            server.project_lambdas()

        # Metrics
        avg_acc[r] = np.mean(test_accuracy)
        worst_acc[r] = np.min(test_accuracy)
        std_acc[r] = np.std(test_accuracy)
        energy[r] = sum(user.Ent * user.Ant for user in users) * psi * M * tau     # joules

        if r % 10 == 0 or r == R - 1:
            print(f"{name} run {rep + 1}/{args.reps} round {r + 1}/{R}: average {avg_acc[r]:.3f}, "
                  f"worst {worst_acc[r]:.3f}, std {std_acc[r]:.3f}, energy {energy[:r + 1].sum():.1f} J")

    np.savez(os.path.join(folder, f'rep{rep + 1}.npz'), rounds=np.arange(1, R + 1), avg_acc=avg_acc,
             worst_acc=worst_acc, std_acc=std_acc, total_energy=np.cumsum(energy))
    print(f"Saved run {rep + 1} in {folder} after {(time.time() - start) / 60:.1f} minutes")
