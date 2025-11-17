import argparse
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE

from data_loader import MnistBwLoader, MnistColorLoader
from vae_models import Encoder, Decoder, VAE

import utils
utils.plt = plt
import losses
losses.np = np
losses.tf = tf

from utils import optimizer, train, plot_grid


def setup(dset_name):
    """
    Set up the VAE and load the MNIST data.
    """
    if dset_name == "mnist_bw":
        latent_dim = 20
        loader = MnistBwLoader()
    else:
        latent_dim = 50
        loader = MnistColorLoader()
    encoder = Encoder(image_type=dset_name, latent_dim=latent_dim)
    decoder = Decoder(image_type=dset_name, latent_dim=latent_dim)
    vae = VAE(encoder, decoder, image_type=dset_name)
    train_ds, test_ds = loader.load_data()
    return vae, train_ds, test_ds


def train_vae_model(vae, train_ds, epochs):
    """
    Train the VAE on the given dataset for a number of epochs.
    """
    train_ds = train_ds.shuffle(10000).batch(128)

    for epoch in range(epochs):
        for x_batch, _ in train_ds:
            train(vae, x_batch, optimizer)

        vae.loss_tracker.reset_states()
        print(f"Finished epoch {epoch + 1}/{epochs}")



def _collect_latent(vae, test_ds, max_points=2000):
    all_z = []
    all_y = []
    count = 0

    for x_batch, y_batch in test_ds.batch(256):
        z_batch, _, _ = vae.encoder(x_batch, training=False)
        z_batch = z_batch.numpy()
        y_batch = y_batch.numpy()

        all_z.append(z_batch)
        all_y.append(y_batch)

        count += z_batch.shape[0]
        if count >= max_points:
            break

    z = np.concatenate(all_z, axis=0)[:max_points]
    y = np.concatenate(all_y, axis=0)[:max_points]
    return z, y


def visualize_latent_space(vae, test_ds, dset_name):
    z, labels = _collect_latent(vae, test_ds, max_points=2000)

    tsne = TSNE(n_components=2, random_state=0)
    z_2d = tsne.fit_transform(z)

    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(z_2d[:, 0], z_2d[:, 1],
                          c=labels, s=5, cmap="tab10")
    plt.colorbar(scatter)
    plt.title(f"TSNE of latent space {dset_name}")

    filename = f"latent_tsne_{dset_name}.png"
    plt.savefig(filename, dpi=200)
    plt.close()

    print(f"Saved latent visualization to {filename}")


def generate_from_prior(vae, dset_name, n_samples=100):
    x_samples = vae.sample_prior(n=n_samples)
    x_samples = x_samples.numpy()
    x_samples = np.clip(x_samples, 0, 1)

    if dset_name == "mnist_bw":
        x_samples = x_samples.reshape(-1, 28, 28)
        plot_grid(x_samples, N=10, C=10, name="bw_prior")
    else:
        plot_grid(x_samples, N=10, C=10, name="color_prior")
        pass

    print("Saved grid of images sampled from prior.")


def generate_from_posterior(vae, test_ds, dset_name, n_samples=100):
    x_batch, _ = next(iter(test_ds.batch(n_samples)))
    x_batch = x_batch[:n_samples]

    z, _, _ = vae.encoder(x_batch, training=False)
    x_hat = vae.decoder(z, training=False).numpy()
    x_hat = np.clip(x_hat, 0, 1)

    if dset_name == "mnist_bw":
        x_hat = x_hat.reshape(-1, 28, 28)
        plot_grid(x_hat, N=10, C=10, name="_bw_posterior")
    else:
        plot_grid(x_hat, N=10, C=10, name="_color_posterior")

    print("Saved the grid of images that are sampled from posterior as 'posterior.pdf'")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dset",
        type=str,
        required=True,
        choices=["mnist_bw", "mnist_color"],
        help="Dataset to use for training, (mnist_bw or mnist_color)"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=20,
        help="Number of training epochs."
    )
    parser.add_argument(
        "--visualize_latent",
        action="store_true",
        help="Visualize the latent space z using t-SNE."
    )
    parser.add_argument(
        "--generate_from_prior",
        action="store_true",
        help="Generate new images by sampling z from the prior p(z)."
    )
    parser.add_argument(
        "--generate_from_posterior",
        action="store_true",
        help="Generate new images by sampling z from the posterior q(z|x)."
    )
    args = parser.parse_args()
    vae, train_ds, test_ds = setup(args.dset)
    train_vae_model(vae, train_ds, epochs=args.epochs)

    if args.visualize_latent:
        visualize_latent_space(vae, test_ds, args.dset)
    if args.generate_from_prior:
        generate_from_prior(vae, args.dset)
    if args.generate_from_posterior:
        generate_from_posterior(vae, test_ds, args.dset)


if __name__ == "__main__":
    main()
