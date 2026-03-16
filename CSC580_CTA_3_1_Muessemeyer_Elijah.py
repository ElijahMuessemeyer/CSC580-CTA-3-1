import numpy as np
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import matplotlib.pyplot as plt

np.random.seed(101)
tf.set_random_seed(101)

x = np.linspace(0, 50, 50)
y = np.linspace(0, 50, 50)

x += np.random.uniform(-4, 4, 50)
y += np.random.uniform(-4, 4, 50)

n = len(x)

plt.figure(figsize=(6, 4))
plt.scatter(x, y, label="Training Data")
plt.legend()
plt.show()

X = tf.placeholder(tf.float32, name="X")
Y = tf.placeholder(tf.float32, name="Y")

W = tf.Variable(np.random.randn(), name="weight")
b = tf.Variable(np.random.randn(), name="bias")

learning_rate = 0.01
training_epochs = 1000

y_pred = tf.add(tf.multiply(X, W), b)
cost = tf.reduce_sum(tf.pow(y_pred - Y, 2)) / (2 * n)
optimizer = tf.train.GradientDescentOptimizer(learning_rate).minimize(cost)

init = tf.global_variables_initializer()

with tf.Session() as sess:
    sess.run(init)

    for epoch in range(training_epochs):
        for (_x, _y) in zip(x, y):
            sess.run(optimizer, feed_dict={X: _x, Y: _y})

    final_cost = sess.run(cost, feed_dict={X: x, Y: y})
    trained_W = sess.run(W)
    trained_b = sess.run(b)

    print("Training cost:", final_cost)
    print("Weight (W):", trained_W)
    print("Bias (b):", trained_b)

    plt.figure(figsize=(6, 4))
    plt.scatter(x, y, label="Training Data")
    plt.plot(x, trained_W * x + trained_b, color="red", label="Fitted Line")
    plt.legend()
    plt.show()