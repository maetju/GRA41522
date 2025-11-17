import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, Sequential
from abc import ABC, abstractmethod
from losses import kl_divergence, log_diag_mvn


class BiCoder(layers.Layer, ABC):
    """ Super class for the Encoder and Decoder class."""
    def __init__(self, image_type, latent_dim):
        super().__init__()
        self.image_type = image_type
        self.latent_dim = latent_dim
        self.network = self._build_network()

    @abstractmethod
    def _build_network(self):
        pass

    def call(self, x):
        return self.network(x)


class Encoder(BiCoder):
    """The encoder class for both datasets, using the neural_networks.py file"""
    def _build_network(self):
        if self.image_type == "mnist_bw":
            input_shape = (28*28,)
            units = 400
            activation  = 'relu'
            latent_dim = self.latent_dim #20
            return Sequential(
                        [ 
                        layers.InputLayer(input_shape=input_shape),
                        layers.Dense(units,activation=activation),
                        layers.Dense(2*self.latent_dim),
                        ]
                        )
        elif self.image_type == "mnist_color":
            input_shape = (28,28,3)
            filters     = 32
            kernel_size = 3
            strides     = 2
            activation  = 'relu'
            latent_dim  = self.latent_dim #50

            return Sequential(
                        [
                        layers.InputLayer(input_shape=input_shape),
                        layers.Conv2D(
                          filters=filters,   kernel_size=kernel_size, strides=strides, activation=activation, padding='same'),
                        layers.Conv2D(
                          filters=2*filters, kernel_size=kernel_size, strides=strides, activation=activation, padding='same'),
                        layers.Conv2D(
                          filters=4*filters, kernel_size=kernel_size, strides=strides, activation=activation, padding='same'),
                        layers.Flatten(),
                        layers.Dense(2*latent_dim)
                        ]
                        )

    def call(self, x):
        h = super().call(x)
        mu = h[:, :self.latent_dim]
        log_var = h[:, self.latent_dim:]
        eps = tf.random.normal(tf.shape(mu))
        z = mu + tf.exp(0.5*log_var) * eps
        return z, mu, log_var


class Decoder(BiCoder):
    """The decoder class for both datasets, using the neural_networks.py file"""
    def _build_network(self):
        if self.image_type == "mnist_bw":
            output_dim  = 28*28
            latent_dim = self.latent_dim
            activation  = 'relu'
            units = 400
            return Sequential(
                        [
                        layers.InputLayer(input_shape=latent_dim),
                        layers.Dense(units,activation=activation),
                        layers.Dense(output_dim),
                        ]
                        )
        elif self.image_type == "mnist_color":
            target_shape = (4,4,128)
            units = np.prod(target_shape)
            latent_dim = self.latent_dim
            activation  = 'relu'
            filters     = 32
            kernel_size = 3
            channel_out=3
            return Sequential(
                        [
                        layers.InputLayer(input_shape=(latent_dim,)),
                        layers.Dense(units=units, activation=activation),
                        layers.Reshape(target_shape=target_shape),
                        layers.Conv2DTranspose(
                            filters=filters*2, kernel_size=kernel_size, strides=2, padding='same',output_padding=0,
                            activation=activation),
                        layers.Conv2DTranspose(
                            filters=filters, kernel_size=kernel_size, strides=2, padding='same',output_padding=1,
                            activation=activation),
                        layers.Conv2DTranspose(
                            filters=channel_out, kernel_size=kernel_size, strides=2, padding='same', output_padding=1),
                        layers.Activation('linear', dtype='float32'),
                        ]
                        )


class VAE(tf.keras.Model):
    """"""
    def __init__(self, encoder, decoder, image_type="mnist_bw", sigma=0.75):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.image_type = image_type
        self.log_sigma = tf.math.log(tf.constant(sigma, tf.float32))
        self.loss_tracker = tf.keras.metrics.Mean(name="loss")

    @property
    def metrics(self):
        return [self.loss_tracker]

    def call(self, x):
        z, mu, log_var = self.encoder(x)
        x_mu = self.decoder(z)
        log_px = log_diag_mvn(x, x_mu, self.log_sigma)
        kl = kl_divergence(mu, log_var)
        loss = -(tf.reduce_mean(log_px - kl))
        self.vae_loss = loss
        self.loss_tracker.update_state(loss)
        return loss

    @tf.function
    def sample_prior(self, n=100):
        z = tf.random.normal((n, self.encoder.latent_dim))
        return self.decoder(z)